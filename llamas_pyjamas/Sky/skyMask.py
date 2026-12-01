"""
llamas_pyjamas.Sky.skyMask
==========================
Identify sky-dominated fibres in a per-colour RSS so the sky-subtraction
framework can (a) leave object flux out of the PCA eigenbasis and (b) anchor
the per-fibre OH scaling on fibres that are genuinely sky-dominated.

Public API
----------
build_sky_fiber_mask(counts, fibermap, config) -> SkyMask
    A :class:`~llamas_pyjamas.Sky.skySelect.SkyMask` (boolean mask + provenance)
    of the fibres treated as sky-dominated.
"""

import logging
import numpy as np

from llamas_pyjamas.Sky.skySelect import SkyMask, build_sky_mask
from llamas_pyjamas.Utils.maskedSums import row_total

logger = logging.getLogger(__name__)


def _decode_column(col):
    """Return a list of stripped python strings from a FITS string column."""
    out = []
    for v in col:
        if isinstance(v, bytes):
            out.append(v.decode().strip())
        else:
            out.append(str(v).strip())
    return out


def white_light(counts: np.ndarray) -> np.ndarray:
    """Per-fibre white-light brightness proxy = total over wavelength, with missing (NaN)
    samples left out rather than counted as zero (:func:`~llamas_pyjamas.Utils.maskedSums.row_total`).

    Parameters
    ----------
    counts : np.ndarray
        ``(n_fiber, n_wave)`` array (the RSS ``COUNTS`` extension is ideal — it
        is throughput-corrected and not sky-subtracted).

    Returns
    -------
    np.ndarray
        ``(n_fiber,)`` white-light flux; non-finite fibres map to ``-inf`` so
        they sort to the faint (rejected) end.
    """
    wl = row_total(counts)
    wl[~np.isfinite(wl)] = -np.inf
    return wl


def benchside_normalise(wl, finite, benchsides, percentile=25.0, clamp=0.3):
    """Remove per-benchside throughput steps from a white-light vector before a global cut.

    Benchsides are fed by different fibre batches (and AR-coating runs), so their residual
    throughput can step by several per cent, and a calibration drift can offset a whole
    camera. A single percentile cut over the IFU then drops entire benchsides from the sky
    set. Each benchside's level is measured from a *low* percentile of its white light
    (the blank-sky population; a median would be pulled up by the target, which usually
    sits on the core benchsides) and divided out relative to the median of those levels.

    Parameters
    ----------
    wl : np.ndarray (n_fiber,)
        White-light flux (``-inf`` for unusable fibres).
    finite : np.ndarray[bool] (n_fiber,)
        Usable fibres.
    benchsides : sequence of str (n_fiber,)
        Benchside label per fibre (FIBERMAP ``BENCHSIDE``).
    percentile : float
        Percentile of each benchside's positive, finite white light used as its level.
    clamp : float
        Factors are limited to ``[1 - clamp, 1 + clamp]`` so a benchside filled by an
        extended object cannot be scaled into the sky set.

    Returns
    -------
    wl_norm : np.ndarray (n_fiber,)
        ``wl`` divided by its benchside factor (unusable fibres untouched).
    factors : dict
        ``{benchside: factor}``; 1.0 for a benchside with too few usable fibres.
    """
    wl = np.asarray(wl, dtype=float)
    benchsides = np.asarray(benchsides)
    usable = np.asarray(finite, bool) & np.isfinite(wl) & (wl > 0)
    levels = {}
    for b in np.unique(benchsides):
        sel = usable & (benchsides == b)
        if sel.sum() >= 10:
            levels[str(b)] = float(np.percentile(wl[sel], percentile))
    factors = {str(b): 1.0 for b in np.unique(benchsides)}
    if len(levels) >= 2:
        ref = float(np.median(list(levels.values())))
        if ref > 0:
            for b, lev in levels.items():
                factors[b] = float(np.clip(lev / ref, 1.0 - clamp, 1.0 + clamp))
    wl_norm = wl.copy()
    for b, f in factors.items():
        sel = usable & (benchsides == b)
        wl_norm[sel] = wl[sel] / f
    return wl_norm, factors


def _maybe_benchside_normalise(wl, finite, fibermap, config):
    """Apply :func:`benchside_normalise` when configured and BENCHSIDE is available.

    Returns ``(wl_used, factors_or_None)``.
    """
    if not getattr(config, "mask_benchside_norm", False):
        return wl, None
    names = getattr(fibermap, "names", []) if fibermap is not None else []
    if fibermap is None or "BENCHSIDE" not in names:
        logger.warning("skyMask: benchside normalisation requested but FIBERMAP has no "
                       "BENCHSIDE column; using the raw white light")
        return wl, None
    benchsides = _decode_column(fibermap["BENCHSIDE"])
    if len(benchsides) != wl.size:
        logger.warning("skyMask: BENCHSIDE length %d != %d fibres; skipping benchside "
                       "normalisation", len(benchsides), wl.size)
        return wl, None
    wl_norm, factors = benchside_normalise(wl, finite, benchsides,
                                           percentile=config.mask_norm_percentile,
                                           clamp=config.mask_norm_clamp)
    logger.info("skyMask: benchside white-light factors (p%.0f, clamp ±%.2f): %s",
                config.mask_norm_percentile, config.mask_norm_clamp,
                ", ".join(f"{b}={f:.3f}" for b, f in sorted(factors.items())))
    return wl_norm, factors


def _skymap_mask(wl, finite, fibermap, config, n_fiber):
    """Sky-fibre mask from a user sky map (selection_method='skymap').

    Returns a boolean array, or None if the map / FIBERMAP positions are
    unavailable so the caller can fall back to the white-light cut.
    """
    from llamas_pyjamas.Sky.skySelect import (load_sky_map, fibres_in_sky_region,
                                              select_sky_fibres)

    if not getattr(config, "sky_map_file", None):
        logger.warning("skyMask: selection_method='skymap' but no sky_map_file set")
        return None
    names = getattr(fibermap, "names", []) if fibermap is not None else []
    if fibermap is None or "BENCHSIDE" not in names or "FIBER_ID" not in names:
        logger.warning("skyMask: skymap needs FIBERMAP BENCHSIDE/FIBER_ID columns")
        return None
    try:
        skymap = load_sky_map(config.sky_map_file)
        benchsides = _decode_column(fibermap["BENCHSIDE"])
        fibers = np.asarray(fibermap["FIBER_ID"])
        ra = np.asarray(fibermap["RA"]) if "RA" in names else None
        dec = np.asarray(fibermap["DEC"]) if "DEC" in names else None
        region = fibres_in_sky_region(benchsides, fibers, skymap, ra=ra, dec=dec)
    except Exception as exc:
        logger.error("skyMask: skymap selection failed (%s)", exc, exc_info=True)
        return None
    mask = select_sky_fibres(wl, finite, method="skymap", in_sky_region=region)
    logger.info("skyMask: skymap selected %d/%d fibres", int(mask.sum()), n_fiber)
    return mask


def build_sky_fiber_mask(counts: np.ndarray, fibermap, config) -> SkyMask:
    """:class:`SkyMask` of the sky-dominated fibres for one colour (the framework's
    PCA-basis / OH-anchor mask).

    Selection logic
    ---------------
    1. If the ``FIBERMAP`` ``FIBER_TYPE`` column explicitly flags ``sky``
       fibres, those are used directly (intersected with the finite/non-dead
       set).
    2. Otherwise fall back to a white-light brightness cut: keep fibres
       fainter than ``sky_fiber_percentile`` (object fibres are the bright
       tail) but brighter than ``bright_reject_percentile`` (drop dead/noisy
       fibres).
    3. ``mask_method == 'none'`` returns every finite fibre.

    Provenance
    ----------
    The white-light cut is a **broad** basis chosen for the PCA eigenstage (a
    narrow ``stratified``/``dimmest`` set would be too few for a stable basis),
    so the returned :class:`SkyMask` records ``method='percentile'`` with the
    *requested* ``config.selection_method`` kept in the provenance; the
    configured selection drives the **base** B-spline model, not this basis.
    Only the PCA stage (``skyResidual.clean_residuals``) uses this mask; the
    OH-scaling stage does not.

    Parameters
    ----------
    counts : np.ndarray
        ``(n_fiber, n_wave)`` white-light source (RSS ``COUNTS``).
    fibermap : astropy.io.fits.FITS_rec or None
        The ``FIBERMAP`` binary table; may be ``None``.
    config : SkySubtractConfig

    Returns
    -------
    SkyMask
    """
    n_fiber = counts.shape[0]
    wl = white_light(counts)
    finite = np.isfinite(wl) & (wl > -np.inf)

    if config.mask_method == "none":
        logger.info("skyMask: mask_method='none' — using all %d finite fibres", finite.sum())
        return SkyMask(finite, method="all", provenance={"mask_method": "none"})

    # 1. Explicit sky fibres from FIBER_TYPE, if available and informative.
    if fibermap is not None and "FIBER_TYPE" in getattr(fibermap, "names", []):
        ftypes = np.array(_decode_column(fibermap["FIBER_TYPE"]))
        if ftypes.shape[0] == n_fiber:
            is_sky = np.array([t.lower() == "sky" for t in ftypes])
            if is_sky.any():
                mask = is_sky & finite
                logger.info("skyMask: %d fibres flagged FIBER_TYPE='sky'", mask.sum())
                return SkyMask(mask, method="fiber_type",
                               provenance={"source": "FIBERMAP FIBER_TYPE"})
            # else: no sky-typed fibres -> fall through to brightness cut

    # 2. Selection method (kept consistent with the base model skyModel_1d).
    #    'middle-third' and 'skymap' map directly; 'dimmest'/'frame'/default
    #    use the faint-population white-light cut below (a broad sky basis the
    #    PCA stage needs — a fixed dimmest-N would be too few for the eigenbasis).
    sm = getattr(config, "selection_method", "dimmest")
    # Brightness-ranked paths rank on benchside-normalised white light (when enabled) so
    # throughput steps between benchsides do not exclude whole benchsides.
    wl_rank, bs_factors = _maybe_benchside_normalise(wl, finite, fibermap, config)
    bs_prov = ({"benchside_norm": {k: round(v, 4) for k, v in sorted(bs_factors.items())},
                "benchside_norm_percentile": float(config.mask_norm_percentile)}
               if bs_factors is not None else {"benchside_norm": None})
    if sm == "middle-third":
        smask = build_sky_mask(wl_rank, finite, method="middle-third", source="framework-basis")
        smask.provenance.update(bs_prov)
        logger.info("skyMask: middle-third selected %d/%d fibres", smask.n_sky, n_fiber)
        return smask
    if sm == "skymap":
        region_mask = _skymap_mask(wl, finite, fibermap, config, n_fiber)
        if region_mask is not None:
            return SkyMask(region_mask, method="skymap",
                           provenance={"sky_map_file": getattr(config, "sky_map_file", None)})
        logger.warning("skyMask: skymap unavailable; falling back to white-light cut")
    elif sm == "frame":
        logger.info("skyMask: selection_method='frame' — the dedicated sky frame "
                    "drives the base SKY template; the framework PCA basis still "
                    "masks the science RSS by faint white-light percentile")

    # 3. White-light brightness cut (broad PCA basis; NOT the base model's selection).
    good_wl = wl_rank[finite]
    if good_wl.size == 0:
        logger.warning("skyMask: no finite fibres; returning all-False mask")
        return SkyMask(np.zeros(n_fiber, dtype=bool), method="percentile",
                       provenance={"requested_selection": sm, "degenerate": True})

    hi = np.percentile(good_wl, config.sky_fiber_percentile)
    lo = np.percentile(good_wl, config.bright_reject_percentile)
    mask = finite & (wl_rank <= hi) & (wl_rank >= lo)

    relaxed = False
    if mask.sum() < 3:
        # Degenerate (e.g. nearly flat field) — relax to everything finite.
        logger.warning("skyMask: brightness cut left %d fibres; relaxing to all "
                       "finite (%d)", mask.sum(), finite.sum())
        mask = finite
        relaxed = True

    logger.info("skyMask: %d/%d fibres selected as sky "
                "(white-light in [%.3g, %.3g])", mask.sum(), n_fiber, lo, hi)
    return SkyMask(mask, method="percentile",
                   provenance={"requested_selection": sm,
                               "sky_fiber_percentile": float(config.sky_fiber_percentile),
                               "bright_reject_percentile": float(config.bright_reject_percentile),
                               "relaxed_to_finite": relaxed,
                               **bs_prov})
