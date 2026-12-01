"""
llamas_pyjamas.Bias.biasChecking
=================================
Diagnostic module for bias quality assessment in the LLAMAS IFU pipeline.

Key components
--------------
build_interfibre_mask  -- build boolean gap mask from a TraceLlamas object's
                          fiberimg attribute (pixels where fiberimg == -1).
_check_single_detector -- compute per-detector bias residual statistics.
run_bias_checks        -- orchestrate checks over all 24 science detectors.
check_calibration_biases -- self-consistency check on a bias FITS file.

The mask cache (_MASK_CACHE) avoids recomputing the inter-fibre mask for
repeated calls with the same tracer object.
"""

import logging
import weakref
import numpy as np
import scipy.ndimage
from astropy.stats import sigma_clipped_stats
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# Module-level in-memory cache: key = (id(tracer), image_type[, min_distance]);
# value = (weakref to the tracer, boolean 2-D mask). An id is only unique while its
# object lives, and bias-first frees each frame's tracers, so a hit must also be the
# same tracer object; entries whose tracer has gone are dropped.
_MASK_CACHE: dict = {}


def _cached_mask(key, tracer):
    hit = _MASK_CACHE.get(key)
    if hit is not None and hit[0]() is tracer:
        return hit[1]
    return None


def _cache_mask(key, tracer, mask):
    for k in [k for k, (ref, _m) in _MASK_CACHE.items() if ref() is None]:
        del _MASK_CACHE[k]
    try:
        _MASK_CACHE[key] = (weakref.ref(tracer), mask)
    except TypeError:          # an object that cannot be weakly referenced: don't cache
        pass

# Image types where scattered light in fibre wings warrants wider gaps
_FLAT_IMAGE_TYPES = frozenset({'dome_flat', 'lamp_flat', 'trace_flat'})


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class DetectorBiasStats:
    """Per-detector bias diagnostics produced by _check_single_detector."""
    bench: str
    side: str
    color: str
    n_interfibre_pixels: int          # number of gap pixels used
    interfibre_bias_median: float     # median of bias data in gap pixels
    interfibre_science_median: float  # median of science data in gap pixels
    residual_median: float            # median of (science - bias) in gap pixels
    residual_std: float               # std of (science - bias) in gap pixels
    test_region_median: float         # median of (science - bias) in rows 30-50
                                      # always computed regardless of mask
    image_type: str                   # 'science', 'dome_flat', etc.
    mask_source: str                  # 'interfibre', 'rows_30_50', or 'none'
    warning_flags: List[str] = field(default_factory=list)


@dataclass
class BiasCheckThresholds:
    """Configurable pass/fail thresholds for bias quality checks."""
    max_residual_median: float = 5.0    # DN — abs(residual_median) must be below this
    max_residual_std: float   = 20.0   # DN — residual_std must be below this
    min_interfibre_pixels: int = 100   # minimum gap pixels for reliable stats


@dataclass
class BiasCheckReport:
    """Aggregated report across all checked detectors."""
    detector_stats: List[DetectorBiasStats] = field(default_factory=list)
    thresholds: BiasCheckThresholds         = field(default_factory=BiasCheckThresholds)
    n_failed: int                           = 0
    failed_detectors: List[str]             = field(default_factory=list)
    summary: str                            = ''


# ---------------------------------------------------------------------------
# Inter-fibre mask builder
# ---------------------------------------------------------------------------

def build_interfibre_mask(tracer,
                           image_shape: Tuple[int, int],
                           image_type: str = 'science') -> np.ndarray:
    """
    Build a boolean mask selecting inter-fibre gap pixels.

    Uses the ``fiberimg`` attribute of a loaded ``TraceLlamas`` object.
    ``fiberimg`` is a 2-D integer array (shape naxis2 × naxis1) where pixels
    belonging to a fibre are set to that fibre's index and inter-fibre gap
    pixels are set to -1 (see TraceLlamas.profileFit in traceLlamasMaster.py).

    For flat-field image types (dome_flat, lamp_flat, trace_flat), one pixel
    of binary erosion is applied to the fibre mask before inverting, widening
    the gap region to avoid contamination from scattered light in fibre wings.

    The result is cached in ``_MASK_CACHE`` keyed on ``(id(tracer), image_type)``
    to avoid recomputing for repeated calls with the same tracer.

    Parameters
    ----------
    tracer : TraceLlamas or None
        A loaded TraceLlamas object with a ``fiberimg`` attribute.
        If None or lacking ``fiberimg``, falls back to a rows 30-50 mask.
    image_shape : (int, int)
        (n_rows, n_cols) of the detector image, used for the fallback mask.
    image_type : str
        One of 'science', 'dome_flat', 'lamp_flat', 'trace_flat'.

    Returns
    -------
    numpy.ndarray
        Boolean array of shape ``image_shape`` where True = inter-fibre gap.
    """
    # Fallback: no tracer or no fiberimg
    if tracer is None or not hasattr(tracer, 'fiberimg') or tracer.fiberimg is None:
        logger.warning(
            "build_interfibre_mask: tracer unavailable or lacks fiberimg; "
            "falling back to rows 30-50 mask"
        )
        mask = np.zeros(image_shape, dtype=bool)
        if image_shape[0] > 50:
            mask[30:50, :] = True
        return mask

    cache_key = (id(tracer), image_type)
    cached = _cached_mask(cache_key, tracer)
    if cached is not None:
        logger.debug(f"build_interfibre_mask: cache hit for {cache_key}")
        return cached

    # Base gap mask: pixels not assigned to any fibre
    gap_mask = (tracer.fiberimg == -1)

    # For flat fields: erode the fibre mask by 1 pixel to widen gaps
    if image_type in _FLAT_IMAGE_TYPES:
        fibre_mask = ~gap_mask
        struct = np.ones((3, 1), dtype=bool)  # vertical structuring element
        eroded_fibre = scipy.ndimage.binary_erosion(fibre_mask, structure=struct)
        gap_mask = ~eroded_fibre
        logger.debug(
            f"build_interfibre_mask: applied 1px erosion for image_type='{image_type}'"
        )

    _cache_mask(cache_key, tracer, gap_mask)
    logger.debug(
        f"build_interfibre_mask: built mask for {cache_key}, "
        f"{gap_mask.sum()} gap pixels ({100*gap_mask.mean():.1f}%)"
    )
    return gap_mask


# ---------------------------------------------------------------------------
# Edge-bias (per-frame DC offset) support
# ---------------------------------------------------------------------------

def build_topbottom_stripe_mask(tracer,
                                image_shape: Tuple[int, int],
                                min_distance: float = 20.0) -> np.ndarray:
    """
    Build a boolean mask of unilluminated pixels that lie far from any fibre.

    LLAMAS traces span the full dispersion (X) range, so the pixels that are
    farther than ``min_distance`` from every fibre are the top/bottom stripes
    *outside* the fibre stack (above the top trace / below the bottom trace).
    Unlike inter-fibre gaps these carry no sky, so the level measured over this
    mask is a clean per-extension bias reference even on science frames.

    Uses the ``fiberimg`` attribute of a loaded ``TraceLlamas`` object (fibre
    pixels are >= 0; non-fibre pixels are -1). A Euclidean distance transform
    gives, at each non-fibre pixel, the distance to the nearest fibre pixel.

    The result is cached in ``_MASK_CACHE`` keyed on
    ``(id(tracer), 'stripe', min_distance)``.

    Parameters
    ----------
    tracer : TraceLlamas or None
        Loaded trace object with a ``fiberimg`` attribute. If unavailable, an
        all-False mask is returned (caller then skips the correction).
    image_shape : (int, int)
        (n_rows, n_cols) of the detector image.
    min_distance : float
        Minimum distance (pixels) from any fibre for a pixel to count as an
        unilluminated stripe pixel.

    Returns
    -------
    numpy.ndarray
        Boolean array of shape ``image_shape`` where True = stripe pixel.
    """
    if tracer is None or not hasattr(tracer, 'fiberimg') or tracer.fiberimg is None:
        logger.warning(
            "build_topbottom_stripe_mask: tracer unavailable or lacks fiberimg; "
            "returning empty mask"
        )
        return np.zeros(image_shape, dtype=bool)

    cache_key = (id(tracer), 'stripe', float(min_distance))
    cached = _cached_mask(cache_key, tracer)
    if cached is not None:
        logger.debug(f"build_topbottom_stripe_mask: cache hit for {cache_key}")
        return cached

    fibre_px = tracer.fiberimg >= 0
    # distance_transform_edt returns, for each True pixel, the distance to the
    # nearest False pixel. Passing ~fibre_px makes fibre pixels the False set, so
    # each non-fibre pixel gets its distance to the nearest fibre.
    dist = scipy.ndimage.distance_transform_edt(~fibre_px)
    mask = dist > float(min_distance)

    _cache_mask(cache_key, tracer, mask)
    logger.debug(
        f"build_topbottom_stripe_mask: {int(mask.sum())} px > {min_distance}px "
        f"from fibres ({100*mask.mean():.1f}%)"
    )
    return mask


def measure_edge_dc_offset(data: np.ndarray,
                           mask: np.ndarray,
                           min_pixels: int = 500) -> Tuple[float, int, str]:
    """
    Measure a robust per-extension DC offset from unilluminated pixels.

    Computes a sigma-clipped (σ=3) median of ``data`` over ``mask``. This is the
    residual bias level to subtract from the whole frame (measured *after* master
    bias subtraction, so it captures the nightly DC drift the static master bias
    misses).

    Parameters
    ----------
    data : numpy.ndarray
        2-D frame (already master-bias-subtracted).
    mask : numpy.ndarray
        Boolean mask of unilluminated pixels (same shape as ``data``).
    min_pixels : int
        Minimum number of mask pixels required. Below this — or when the masked
        data is constant (a placeholder extension) — no correction is made.

    Returns
    -------
    (offset, n_pixels, source) : (float, int, str)
        ``offset`` is the DC level (DN) to subtract, or 0.0 when skipped.
        ``source`` is ``'ok'`` or ``'skipped'``.
    """
    data = np.asarray(data, dtype=np.float64)
    n = int(np.count_nonzero(mask))
    if n < int(min_pixels):
        logger.warning(
            f"measure_edge_dc_offset: only {n} mask pixels (< {min_pixels}); "
            f"skipping edge-bias correction"
        )
        return 0.0, n, 'skipped'

    vals = data[mask]
    # Constant masked data => placeholder extension; nothing meaningful to subtract.
    if np.nanmin(vals) == np.nanmax(vals):
        logger.info("measure_edge_dc_offset: constant masked data (placeholder?); skipping")
        return 0.0, n, 'skipped'

    _, median, _ = sigma_clipped_stats(vals, sigma=3, maxiters=5)
    return float(median), n, 'ok'


def measure_edge_linear(data: np.ndarray,
                        mask: np.ndarray,
                        min_pixels: int = 500) -> dict:
    """
    Measure the residual bias separately in the bottom and top unilluminated stripes.

    Some cameras' bias structure varies along y from frame to frame (green 1A flips
    between two states differing by ~30 DN bottom-to-top), and a master dark carries
    the state its frames were taken in. A single DC level cannot remove that, but the
    stripes below and above the fibre stack sit at the two ends of the chip, so their
    separate levels define a linear bias ramp in y. The inter-fibre gaps are not used:
    they carry 10-20 DN of fibre-wing and scattered light.

    Parameters
    ----------
    data : numpy.ndarray
        2-D frame (master bias, and dark where matched, already subtracted).
    mask : numpy.ndarray
        Boolean stripe mask (``build_topbottom_stripe_mask``).
    min_pixels : int
        Minimum mask pixels required in *each* stripe.

    Returns
    -------
    dict
        ``status`` ('ok' or 'skipped'), ``bottom``/``top`` levels (DN), ``y_bottom``/
        ``y_top`` (median row of each stripe's pixels), ``n_bottom``/``n_top``.
        :func:`edge_linear_model` turns it into a per-row level.
    """
    data = np.asarray(data, dtype=np.float64)
    out = {'status': 'skipped', 'bottom': float('nan'), 'top': float('nan'),
           'y_bottom': float('nan'), 'y_top': float('nan'), 'n_bottom': 0, 'n_top': 0}
    mask = np.asarray(mask, dtype=bool)
    mid = data.shape[0] // 2
    for name, rows_sl in (('bottom', slice(0, mid)), ('top', slice(mid, None))):
        part = np.zeros_like(mask)
        part[rows_sl] = mask[rows_sl]
        n = int(np.count_nonzero(part))
        out[f'n_{name}'] = n
        if n < int(min_pixels):
            return out
        vals = data[part]
        if np.nanmin(vals) == np.nanmax(vals):     # placeholder extension
            return out
        _, med, _ = sigma_clipped_stats(vals, sigma=3, maxiters=5)
        out[name] = float(med)
        out[f'y_{name}'] = float(np.median(np.nonzero(part)[0]))
    if not (out['y_top'] > out['y_bottom']):
        return out
    out['status'] = 'ok'
    return out


def edge_linear_model(fit: dict, n_rows: int) -> np.ndarray:
    """Per-row residual bias from :func:`measure_edge_linear` (linear in y through both stripes)."""
    y = np.arange(n_rows, dtype=np.float64)
    slope = (fit['top'] - fit['bottom']) / (fit['y_top'] - fit['y_bottom'])
    return fit['bottom'] + slope * (y - fit['y_bottom'])


# Unlit detector columns, in PIPELINE orientation, that receive no fibre light on sky:
# green's red end, beyond the dichroic cut (pipeline x increases to the red; raw x 2-47).
# Measured on ut20261001_02: fibre minus gap <= 1.5 DN on 1800 s science frames, and no
# diffuse pedestal (block minus the stripe line flat to ~1 DN where a dark was subtracted).
# NOT dark in twilight or lamp flats (the dichroic roll-off passes 100-500 DN of a red
# continuum), so the block is only used on science, standard and sky frames.
EDGE_BLOCK_COLUMNS = {'green': (2000, 2045)}
EDGE_BLOCK_WINDOW = 64      # rows; running-median width of the block profile


def edge_block_curvature(data: np.ndarray, fit: dict, columns: Tuple[int, int],
                         window: int = EDGE_BLOCK_WINDOW) -> np.ndarray:
    """Per-row bias curvature beyond the stripe line, from an unlit column block.

    Some bias structure varies along y in a way a line through the bottom and top stripes
    cannot follow (green 1A: 4-8 DN left after the line). Where a block of columns gets no
    light, its per-row median minus the line is that curvature. It is smoothed with a
    running median of `window` rows, then a linear term is removed so it is exactly zero
    at both stripe centres: the stripes, which average every column outside the slit,
    stay the anchors of the bias model.

    Parameters
    ----------
    data : numpy.ndarray
        2-D frame in pipeline orientation, master bias (and dark) subtracted.
    fit : dict
        ``status == 'ok'`` result of :func:`measure_edge_linear` on the same frame.
    columns : (int, int)
        First and last unlit column, inclusive, in pipeline orientation.

    Returns
    -------
    numpy.ndarray
        Curvature C(y), one value per row, to subtract in addition to the line.
    """
    x0, x1 = columns
    line = edge_linear_model(fit, data.shape[0])
    block = np.nanmedian(np.asarray(data, dtype=np.float64)[:, x0:x1 + 1], axis=1) - line
    block = np.where(np.isfinite(block), block, 0.0)
    curv = scipy.ndimage.median_filter(block, size=int(window), mode='nearest')
    yb, yt = fit['y_bottom'], fit['y_top']
    cb = float(np.interp(yb, np.arange(curv.size), curv))
    ct = float(np.interp(yt, np.arange(curv.size), curv))
    y = np.arange(curv.size, dtype=np.float64)
    return curv - (cb + (ct - cb) * (y - yb) / (yt - yb))


# ---------------------------------------------------------------------------
# Single-detector check
# ---------------------------------------------------------------------------

def _check_single_detector(frame_ext_data: np.ndarray,
                            bias_ext_data: np.ndarray,
                            tracer,
                            image_type: str,
                            bench: str,
                            side: str,
                            color: str,
                            thresholds: BiasCheckThresholds = None) -> DetectorBiasStats:
    """
    Compute bias residual statistics for a single detector extension.

    Parameters
    ----------
    frame_ext_data : numpy.ndarray
        Raw 2-D science or flat frame data for this detector.
    bias_ext_data : numpy.ndarray
        Bias frame data for this detector (same shape).
    tracer : TraceLlamas or None
        Loaded trace object for this detector (provides fiberimg).
    image_type : str
        Frame type string (e.g. 'science', 'dome_flat').
    bench, side, color : str
        Camera identifiers for this detector.
    thresholds : BiasCheckThresholds, optional
        Pass/fail thresholds. Uses defaults if None.

    Returns
    -------
    DetectorBiasStats
    """
    if thresholds is None:
        thresholds = BiasCheckThresholds()

    warnings = []
    shape = frame_ext_data.shape

    # Effective residual threshold — relaxed for flats (scattered light)
    eff_max_median = (thresholds.max_residual_median * 1.5
                      if image_type in _FLAT_IMAGE_TYPES
                      else thresholds.max_residual_median)

    # --- Build inter-fibre mask ---
    gap_mask = build_interfibre_mask(tracer, shape, image_type)
    mask_source = 'rows_30_50' if (tracer is None or not hasattr(tracer, 'fiberimg')
                                   or tracer.fiberimg is None) else 'interfibre'

    n_gap = int(gap_mask.sum())

    if n_gap < thresholds.min_interfibre_pixels:
        logger.warning(
            f"_check_single_detector {bench}{side} {color}: only {n_gap} gap pixels "
            f"(< {thresholds.min_interfibre_pixels}); stats may be unreliable"
        )
        warnings.append(f"low_gap_pixels:{n_gap}")
        mask_source = 'none'

    # --- Gap-region statistics ---
    if n_gap > 0:
        sci_gap  = frame_ext_data[gap_mask].astype(float)
        bias_gap = bias_ext_data[gap_mask].astype(float)
        interfibre_sci_med  = float(np.nanmedian(sci_gap))
        interfibre_bias_med = float(np.nanmedian(bias_gap))
        residual            = sci_gap - bias_gap
        res_median          = float(np.nanmedian(residual))
        res_std             = float(np.nanstd(residual))
    else:
        interfibre_sci_med  = np.nan
        interfibre_bias_med = np.nan
        res_median          = np.nan
        res_std             = np.nan

    # --- Test-region check: always rows 30-50, independent of mask ---
    try:
        residual_img = frame_ext_data.astype(float) - bias_ext_data.astype(float)
        test_med = float(np.nanmedian(residual_img[30:51, :]))
    except Exception:
        test_med = np.nan

    # --- Flag threshold violations ---
    if not np.isnan(res_median) and abs(res_median) > eff_max_median:
        warnings.append(f"high_residual_median:{res_median:.1f}DN")
    if not np.isnan(res_std) and res_std > thresholds.max_residual_std:
        warnings.append(f"high_residual_std:{res_std:.1f}DN")

    return DetectorBiasStats(
        bench=bench,
        side=side,
        color=color,
        n_interfibre_pixels=n_gap,
        interfibre_bias_median=interfibre_bias_med,
        interfibre_science_median=interfibre_sci_med,
        residual_median=res_median,
        residual_std=res_std,
        test_region_median=test_med,
        image_type=image_type,
        mask_source=mask_source,
        warning_flags=warnings,
    )


# ---------------------------------------------------------------------------
# Orchestration helpers
# ---------------------------------------------------------------------------

def _match_bias_hdu(bias_hdul, bench: str, side: str, color: str):
    """Return the bias HDU matching (bench, side, color), or None."""
    target_bench = str(bench)
    target_side  = side.upper()
    target_color = color.lower()

    for hdu in bias_hdul[1:]:
        hdr = hdu.header
        if 'COLOR' in hdr and 'BENCH' in hdr and 'SIDE' in hdr:
            if (str(hdr['BENCH']) == target_bench and
                    str(hdr['SIDE']).upper() == target_side and
                    str(hdr['COLOR']).lower() == target_color):
                return hdu
        elif 'CAM_NAME' in hdr:
            cam = hdr['CAM_NAME']
            parts = cam.split('_')
            if len(parts) >= 2:
                c_color = parts[1].lower()
                c_bench = parts[0][0]
                c_side  = parts[0][1].upper()
                if c_color == target_color and c_bench == target_bench and c_side == target_side:
                    return hdu
    return None


def run_bias_checks(science_hdul,
                    bias_hdul,
                    tracers_by_cam: Dict[Tuple[str, str, str], object],
                    image_type: str = 'science',
                    thresholds: BiasCheckThresholds = None) -> BiasCheckReport:
    """
    Run bias quality checks across all science detector extensions.

    Parameters
    ----------
    science_hdul : astropy.io.fits.HDUList
        Science (or flat) FITS HDUList, extensions 1-24.
    bias_hdul : astropy.io.fits.HDUList
        Bias FITS HDUList, extensions 1-24.
    tracers_by_cam : dict
        Keys are (bench, side, color) tuples; values are loaded TraceLlamas
        objects. Pass an empty dict if no tracers are available.
    image_type : str
        Frame type string passed through to _check_single_detector.
    thresholds : BiasCheckThresholds, optional

    Returns
    -------
    BiasCheckReport
    """
    if thresholds is None:
        thresholds = BiasCheckThresholds()

    report = BiasCheckReport(thresholds=thresholds)

    for hdu in science_hdul[1:]:
        hdr = hdu.header
        if hdu.data is None:
            continue

        # Extract camera identifiers
        if 'COLOR' in hdr and 'BENCH' in hdr and 'SIDE' in hdr:
            color = str(hdr['COLOR']).lower()
            bench = str(hdr['BENCH'])
            side  = str(hdr['SIDE']).upper()
        elif 'CAM_NAME' in hdr:
            cam   = hdr['CAM_NAME']
            parts = cam.split('_')
            color = parts[1].lower() if len(parts) >= 2 else 'unknown'
            bench = parts[0][0] if parts else '?'
            side  = parts[0][1].upper() if parts and len(parts[0]) >= 2 else '?'
        else:
            logger.warning("run_bias_checks: extension missing camera header keywords; skipping")
            continue

        bias_hdu = _match_bias_hdu(bias_hdul, bench, side, color)
        if bias_hdu is None:
            logger.warning(f"run_bias_checks: no bias extension for {bench}{side} {color}; skipping")
            continue

        tracer = tracers_by_cam.get((bench, side, color), None)

        stats = _check_single_detector(
            frame_ext_data=hdu.data,
            bias_ext_data=bias_hdu.data,
            tracer=tracer,
            image_type=image_type,
            bench=bench,
            side=side,
            color=color,
            thresholds=thresholds,
        )
        report.detector_stats.append(stats)

        if stats.warning_flags:
            cam_id = f"{bench}{side}_{color}"
            report.n_failed += 1
            report.failed_detectors.append(cam_id)

    n_total = len(report.detector_stats)
    report.summary = (
        f"Bias check: {n_total} detectors checked, "
        f"{report.n_failed} failed thresholds "
        f"({', '.join(report.failed_detectors) or 'none'})"
    )
    logger.info(report.summary)
    return report


def check_calibration_biases(bias_hdul,
                              tracers_by_cam: Dict[Tuple[str, str, str], object],
                              thresholds: BiasCheckThresholds = None) -> BiasCheckReport:
    """
    Self-consistency check: compare each bias extension against the median
    of all 24 bias extensions.

    Parameters
    ----------
    bias_hdul : astropy.io.fits.HDUList
        Bias FITS HDUList with 24 camera extensions.
    tracers_by_cam : dict
        Keys are (bench, side, color); values are TraceLlamas objects.
    thresholds : BiasCheckThresholds, optional

    Returns
    -------
    BiasCheckReport
    """
    if thresholds is None:
        thresholds = BiasCheckThresholds()

    # Build a reference "median bias" from all valid extensions
    valid_data = [hdu.data.astype(float) for hdu in bias_hdul[1:]
                  if hdu.data is not None]
    if not valid_data:
        logger.error("check_calibration_biases: no valid bias extensions found")
        return BiasCheckReport(thresholds=thresholds,
                               summary="ERROR: no valid bias extensions")

    reference = np.nanmedian(np.stack(valid_data, axis=0), axis=0)

    # Build a synthetic HDUList where every extension is the reference
    from astropy.io import fits as _fits
    ref_hdul = _fits.HDUList([bias_hdul[0]])
    for hdu in bias_hdul[1:]:
        ref_ext = _fits.ImageHDU(data=reference, header=hdu.header)
        ref_hdul.append(ref_ext)

    return run_bias_checks(
        science_hdul=bias_hdul,
        bias_hdul=ref_hdul,
        tracers_by_cam=tracers_by_cam,
        image_type='science',
        thresholds=thresholds,
    )
