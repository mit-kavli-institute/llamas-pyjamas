"""Fibre-to-fibre flat fielding for LLAMAS.

Computes and applies relative throughput corrections per fibre using either:
- **Twilight + Lamp** (Branch A): spatial throughput from a twilight flat,
  wavelength-dependent shape from lamp smooth models.
- **Lamp-only** (Branch B): direct ratio of each fibre's smooth model to the
  per-benchside median reference.

The correction ``C_i(λ)`` is stored in a multi-extension FITS file and
applied to science RSS files by dividing the FLUX and ERROR arrays.
"""

import os
import json
import logging
from collections import defaultdict
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clip
from datetime import datetime
from numpy.polynomial.polynomial import polyvander2d
from scipy.ndimage import label, median_filter
from llamas_pyjamas.Image.WhiteLightModule import FiberMap_LUT
from llamas_pyjamas.Extract.extractLlamas import ExtractLlamas, save_extractions
logger = logging.getLogger(__name__)

# Bounds for the correction factor — prevents catastrophic edge divisions
CORRECTION_CLAMP = (0.2, 5.0)

# Minimum reference flux to apply correction (below this → C_i = 1.0)
MIN_REF_FLUX = 100.0

# Quality checks reported by assess_fibre_flat.
# A fibre whose T_i lies this many robust sigma (1.4826 x MAD) from its benchside
# median is counted as an outlier.
TI_OUTLIER_SIGMA = 5.0
# A benchside's T_i scatter is an outlier above this multiple of the median scatter
# of the other benchsides of the same colour.
TI_RELATIVE_OUTLIER = 1.5
# PROVISIONAL ceiling on the sky scatter left within a benchside after the flat (%).
# Set from what a working flat should leave -- twilight-to-twilight repeatability is
# 0.3-1%, plus allowance for sky gradient and faint sources -- not from current runs.
# Revisit once the flat has been validated on more nights.
FF_RESIDUAL_CEILING_PCT = 3.0
# A frame measures the residual only if the noise on its band sky level is below
# this, so it can resolve the ceiling.
FF_RESIDUAL_MAX_NOISE_PCT = FF_RESIDUAL_CEILING_PCT / 3

BENCHSIDES = tuple(f"{b}{s}" for b in '1234' for s in 'AB')

# Narrow structure in the lamp shape W_i: each fibre's W_i divided by its running median
# over NARROW_WINDOW pixels, minus 1, on the central 80% of its range. A working flat's
# narrow structure is at the level of twilight-to-twilight repeatability (0.3-1%), so the
# ceiling is PROVISIONAL, set from that, not from current runs. NARROW_DIP_PCT counts
# line-like dips (each becomes an emission bump when the science is divided by C_i).
NARROW_WINDOW = 25
NARROW_CEILING_PCT = 1.0
NARROW_DIP_PCT = 5.0
# A W_i dip deeper than TWILIGHT_DIP_PCT should also be in an independent twilight (the
# fibre divided by the median of its +-TWILIGHT_NEIGHBOURS neighbours, which removes the
# solar spectrum) at no less than half its depth. More than TWILIGHT_UNCONFIRMED_MAX of
# them missing there (PROVISIONAL) means the lamp put them in, not the fibre.
TWILIGHT_DIP_PCT = 2.0
TWILIGHT_NEIGHBOURS = 4
TWILIGHT_UNCONFIRMED_MAX = 0.2

# Version of the _FF products (and of fibre_flat_corrections.fits), stamped as FFVER.
# 2 (2026-11-14): the flat divides by C_i / THRUPUT; before, it divided by C_i on top of the
# RSS throughput, which applied the fibre throughput twice.
# 3 (2026-12-05): the colour shape W_i comes from the twilight (fibre_flat_shape = twilight),
# not the lamp. A sensfunc must come from a standard at the same FFVER.
# 4 (2026-12-12): each fibre's level is scaled by the night-sky superflat s_i (Flat/superFlat.py,
# SFLAT/SFLATN/SFLATNF cards); s_i = 1 (SFLAT = none) when the run cannot build one. The twilight
# T_i is the twilight integral itself: the 2-D gradient fit and the lamp bench-side offsets are
# gone (validated on oct26 night 2: they left +-15% bench-side steps; the plain twilight is ~4x
# flatter on the night sky). The lamp offsets survive only for a bench side with no twilight.
FFVER = 4
FFVER_CHANGES = {
    2: "the fibre throughput was divided out twice",
    3: "the fibre colour shape W_i came from the lamp flat, not the twilight",
    4: "the fibre levels came from a twilight fitted with a gradient and re-scaled by lamp "
       "bench-side offsets, with no night-sky superflat",
}
# Night-sky superflat cards carried from the corrections file to the _FF products.
SFLAT_CARDS = ('SFLAT', 'SFLATN', 'SFLATNF', 'SFLATWHY')

# Twilight colour shape W_i (fibre_flat_shape = twilight). Each twilight fibre is divided by
# the benchside median twilight (which removes the solar and telluric spectrum) and smoothed
# by a running median of TWILIGHT_SHAPE_WINDOW pixels. Validated on oct26 against the night
# sky: twilight matches each fibre's colour to 0.7-2.6% vs 1.9-5.2% for the lamp, with the 51
# and 12 pixel windows equal (51 is steadier in faint blue twilight).
TWILIGHT_SHAPE_WINDOW = 51
# Pixels with a benchside reference below this fraction of its peak (dichroic roll-off, far
# blue) or inside these bands are not measured. Deep telluric and solar features: there a
# fibre-to-fibre difference in line width leaks through the ratio to the median fibre.
TWILIGHT_SHAPE_MIN_REF_FRAC = 0.05
TWILIGHT_SHAPE_MASK = (
    (3925.0, 3980.0),     # solar Ca II H & K
    (6860.0, 6960.0),     # O2 B band
    (7160.0, 7340.0),     # H2O
    (7585.0, 7710.0),     # O2 A band
    (8120.0, 8350.0),     # H2O
    (9290.0, 9680.0),     # H2O
)
# A fibre needs at least this fraction of its pixels measured, else it keeps the lamp W_i.
TWILIGHT_SHAPE_MIN_VALID = 0.5
FIBRE_FLAT_SHAPES = ('twilight', 'lamp')

# RSS MASK bitmask flags written by apply_fibre_flat_to_rss (registry in File/llamasRSS.py)
from llamas_pyjamas.File.llamasRSS import (  # noqa: E402
    MASK_FLAT_LAMP_ONLY, MASK_UNMAPPED_FIBRE_INTERP, MASK_NOT_FLAT_FIELDED, RSSStageError)
from llamas_pyjamas.Utils.maskedSums import band_integral  # noqa: E402
from llamas_pyjamas.Utils.deadfibers import live_row_index  # noqa: E402
from llamas_pyjamas.Utils.recipes import (CalibrationRecipeError, check_recipe,  # noqa: E402
                                          recipe_hash, run_extraction_method, stamp_recipe,
                                          write_recipe_sidecar)


# ──────────────────────────────────────────────────────────────────────────────
# Shared utilities
# ──────────────────────────────────────────────────────────────────────────────

def _load_smooth_models(smooth_models_file):
    """Load the smooth models FITS into a dict keyed by extension name.

    Returns
    -------
    models : dict
        ``{ext_name: {'fiber_ids': array, 'smooth': 2D, 'wave': 2D,
        'channel': str, 'bench': str, 'side': str}}``
    """
    models = {}
    with fits.open(smooth_models_file) as hdul:
        if hdul[0].header.get('FIBIDS') != 'physical':
            raise CalibrationRecipeError(
                f"{os.path.basename(smooth_models_file)} labels fibres by extraction row, "
                f"not physical fibre id, so fibres above a dead fibre would get their "
                f"neighbour's flat. Rebuild the flat products (re-run with clobber = true).")
        check_recipe(hdul[0].header, 'lamp_flat', what=os.path.basename(smooth_models_file))
        for ext in hdul[1:]:
            ext_name = ext.header['EXTNAME']
            models[ext_name] = {
                'fiber_ids': ext.data['FIBER_ID'].copy(),
                'smooth': ext.data['SMOOTH'].copy(),
                'wave': ext.data['WAVE'].copy(),
                'channel': ext.header['CHANNEL'],
                'bench': ext.header['BENCH'],
                'side': ext.header['SIDE'],
            }
    logger.info(f"Loaded smooth models from {smooth_models_file}: "
                f"{len(models)} extensions")
    return models


def _compute_benchside_reference(smooth_arr, wave_arr):
    """Compute the median reference spectrum for one benchside.

    Resamples all fibres onto a common wavelength grid, takes the
    per-wavelength median, then returns both the common grid and the
    reference spectrum.

    Parameters
    ----------
    smooth_arr : ndarray, shape (n_fibres, n_pix)
        Smooth model per fibre.
    wave_arr : ndarray, shape (n_fibres, n_pix)
        Wavelength grid per fibre.

    Returns
    -------
    common_wave : ndarray, shape (n_common,)
        Common wavelength grid.
    reference : ndarray, shape (n_common,)
        Median reference spectrum on the common grid.
    """
    # Determine common grid from the union of all fibre wavelength ranges
    valid_waves = wave_arr[np.isfinite(wave_arr) & (wave_arr > 0)]
    if len(valid_waves) == 0:
        logger.warning("No valid wavelength data for benchside reference")
        return np.array([]), np.array([])

    w_min = np.min(valid_waves)
    w_max = np.max(valid_waves)

    # Median wavelength step across all fibres
    steps = []
    for i in range(wave_arr.shape[0]):
        w = wave_arr[i]
        good = np.isfinite(w) & (w > 0)
        if np.sum(good) > 10:
            dw = np.median(np.abs(np.diff(w[good])))
            if dw > 0:
                steps.append(dw)
    if not steps:
        return np.array([]), np.array([])

    dw_common = np.median(steps)
    n_common = int(np.ceil((w_max - w_min) / dw_common)) + 1
    common_wave = np.linspace(w_min, w_max, n_common)

    # Resample each fibre onto the common grid
    resampled = np.full((smooth_arr.shape[0], n_common), np.nan)
    for i in range(smooth_arr.shape[0]):
        w = wave_arr[i]
        s = smooth_arr[i]
        good = np.isfinite(w) & np.isfinite(s) & (w > 0) & (s > 0)
        if np.sum(good) > 10:
            resampled[i] = np.interp(common_wave, w[good], s[good],
                                     left=np.nan, right=np.nan)

    reference = np.nanmedian(resampled, axis=0)
    return common_wave, reference


def _write_corrections_fits(corrections, output_path, method, header_extra=None,
                            lamp_only_benchsides=None):
    """Write fibre flat corrections to a multi-extension FITS file.

    For each benchside, writes a BinTableHDU with FIBER_ID, CORRECTION,
    and WAVE columns, followed by an ImageHDU with the reference spectrum.

    Parameters
    ----------
    corrections : dict
        ``{ext_name: {'fiber_ids': array, 'correction': 2D, 'wave': 2D,
        'channel': str, 'bench': str, 'side': str, 'n_ref': int,
        'common_wave': 1D, 'reference': 1D}}``
    output_path : str
        Output FITS path.
    method : str
        'twilight' or 'lamp_only'.
    header_extra : dict, optional
        Extra keywords for the primary header.
    """
    primary = fits.PrimaryHDU()
    primary.header['DATE'] = (datetime.now().isoformat(), 'File creation date')
    primary.header['METHOD'] = (method, 'Fibre flat method')
    primary.header['FIBIDS'] = ('physical', 'FIBER_ID is the fibremap position')
    primary.header['HISTORY'] = f'Fibre-to-fibre flat corrections ({method})'
    if header_extra:
        for k, v in header_extra.items():
            primary.header[k] = v
    hdul = fits.HDUList([primary])

    for ext_name in sorted(corrections.keys()):
        data = corrections[ext_name]
        fiber_ids = data['fiber_ids']
        corr = data['correction']
        wave = data['wave']
        naxis1 = corr.shape[1] if corr.ndim == 2 else 0

        if len(fiber_ids) == 0:
            continue

        # BinTable: per-fibre corrections on native grid
        fibre_flags = data.get('fibre_flags',
                                np.zeros(len(fiber_ids), dtype=np.int16))
        correction_var = data.get('correction_var', np.zeros_like(corr))
        cols = [
            fits.Column(name='FIBER_ID', format='J', array=fiber_ids),
            fits.Column(name='CORRECTION', format=f'{naxis1}D', array=corr),
            fits.Column(name='WAVE', format=f'{naxis1}D', array=wave),
            fits.Column(name='FLAGS', format='I', array=fibre_flags),
            fits.Column(name='CORRECTION_VAR',
                        format=f'{naxis1}D', array=correction_var),
        ]
        tbl = fits.BinTableHDU.from_columns(cols)
        tbl.header['EXTNAME'] = ext_name
        tbl.header['CHANNEL'] = data['channel']
        tbl.header['BENCH'] = data['bench']
        tbl.header['SIDE'] = data['side']
        tbl.header['NREF'] = (data['n_ref'], 'Fibres used for median reference')
        for key, card in data.get('header', {}).items():
            tbl.header[key] = card
        # Per-benchside provenance: a benchside processed under the twilight
        # method but lacking twilight data actually used a lamp-only T_i.
        if lamp_only_benchsides and ext_name in lamp_only_benchsides:
            tbl.header['METHOD'] = 'lamp_only'
        else:
            tbl.header['METHOD'] = method
        hdul.append(tbl)

        # ImageHDU: benchside reference spectrum on common grid
        common_wave = data.get('common_wave', np.array([]))
        reference = data.get('reference', np.array([]))
        if len(reference) > 0:
            ref_hdu = fits.ImageHDU(data=reference.astype(np.float64))
            ref_hdu.header['EXTNAME'] = f'{ext_name}_REF'
            ref_hdu.header['CRVAL1'] = (common_wave[0], 'Start wavelength (A)')
            dw = common_wave[1] - common_wave[0] if len(common_wave) > 1 else 1.0
            ref_hdu.header['CDELT1'] = (dw, 'Wavelength step (A)')
            ref_hdu.header['CRPIX1'] = (1, 'Reference pixel')
            ref_hdu.header['CTYPE1'] = 'WAVE'
            ref_hdu.header['CUNIT1'] = 'Angstrom'
            hdul.append(ref_hdu)

    hdul.writeto(output_path, overwrite=True)
    logger.info(f"Fibre flat corrections written: {output_path} "
                f"({len(hdul) - 1} extensions, method={method})")
    return output_path


def _robust_scatter_pct(values):
    """1.4826 x MAD about the median, as a percentage of the median (NaN if < 20 values)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    if v.size < 20:
        return np.nan
    med = np.median(v)
    return float(1.4826 * np.median(np.abs(v - med)) / med * 100)


def _band_sky_level(counts, error, wave, good, correction, tp=1.0):
    """One fibre's sky level raw, with the RSS throughput only, after the flat, and its noise.

    The level is the median over the central 80% of the fibre's wavelength range of:
    COUNTS x ``tp`` (raw: no throughput correction), COUNTS (the RSS throughput ``tp``
    only) and COUNTS / ``correction`` (after the flat). Returns
    ``(raw, throughput_only, after, fractional_noise)``, or None for a fibre with too
    little usable data.
    """
    ok = good & np.isfinite(wave) & (wave > 0) & np.isfinite(counts) & (counts != 0)
    if np.sum(ok) < 50:
        return None
    lo, hi = np.min(wave[ok]), np.max(wave[ok])
    band = ok & (wave >= lo + 0.1 * (hi - lo)) & (wave <= hi - 0.1 * (hi - lo))
    if np.sum(band) < 50:
        return None
    before = float(np.median(counts[band]))
    if before <= 0:
        return None
    after = float(np.median(counts[band] / correction[band]))
    err = error[band]
    err = err[np.isfinite(err)]
    # Noise on a median of n samples ~ 1.2533 x the noise on their mean.
    noise = 1.2533 * float(np.sqrt(np.sum(err ** 2))) / err.size / before if err.size else np.nan
    return before * tp, before, after, noise


def _narrow(values, wave):
    """One fibre's narrow structure: values / running median - 1, NaN outside the central 80%."""
    values = np.asarray(values, dtype=float)
    wave = np.asarray(wave, dtype=float)
    out = np.full(values.shape, np.nan)
    ok = np.isfinite(values) & (values > 0) & np.isfinite(wave) & (wave > 0)
    if ok.sum() < 3 * NARROW_WINDOW:
        return out
    lo, hi = wave[ok].min(), wave[ok].max()
    band = ok & (wave >= lo + 0.1 * (hi - lo)) & (wave <= hi - 0.1 * (hi - lo))
    ratio = np.full(values.shape, np.nan)
    ratio[ok] = values[ok] / median_filter(values[ok], NARROW_WINDOW, mode='nearest') - 1
    out[band] = ratio[band]
    return out


def _dips(narrow, depth_pct):
    """Index arrays of the contiguous runs where ``narrow`` is below -depth_pct %."""
    lab, n = label(np.nan_to_num(narrow, nan=0.0) < -depth_pct / 100)
    return [np.flatnonzero(lab == k) for k in range(1, n + 1)]


def _narrow_cards(w_rows, wave_rows):
    """Header cards on the narrow structure of a benchside's W_i (``WINRMS``, ``WINDIP``)."""
    rms, n_dips = [], 0
    for w, wv in zip(w_rows, wave_rows):
        r = _narrow(w, wv)
        r = r[np.isfinite(r)]
        if r.size < NARROW_WINDOW:
            continue
        rms.append(1.4826 * np.median(np.abs(r - np.median(r))) * 100)
        n_dips += len(_dips(_narrow(w, wv), NARROW_DIP_PCT))
    if not rms:
        return {}
    return {'WINRMS': (round(float(np.median(rms)), 3),
                       'median narrow rms of W_i, % (robust)'),
            'WINDIP': (n_dips, f'narrow W_i dips deeper than {NARROW_DIP_PCT:g}%')}


def _twilight_dip_cards(w_rows, wave_rows, fiber_ids, twi_ext):
    """Header cards checking the W_i dips of a benchside against its twilight.

    Each twilight fibre, resampled to a common grid, is divided by the median of its
    +-TWILIGHT_NEIGHBOURS neighbours, which removes the solar spectrum. A W_i dip deeper
    than TWILIGHT_DIP_PCT counts as unconfirmed when that ratio's mean over the dip is
    less than half the dip's mean depth. ``WIDIPN`` dips tested, ``WIDIPTW`` the fraction
    unconfirmed.
    """
    counts, wave = twi_ext.counts, twi_ext.wave
    if wave is None or wave.shape[0] != counts.shape[0]:
        return {}
    row_of = live_row_index(counts.shape[0], getattr(twi_ext, 'dead_fibers', []) or [])
    rows = [row_of.get(int(f)) for f in fiber_ids]
    finite = wave[np.isfinite(wave) & (wave > 0)]
    if finite.size == 0:
        return {}
    grid = np.linspace(finite.min(), finite.max(), counts.shape[1])
    resampled = np.full((len(rows), grid.size), np.nan)
    for i, row in enumerate(rows):
        if row is None:
            continue
        ok = np.isfinite(wave[row]) & (wave[row] > 0) & np.isfinite(counts[row]) & (counts[row] > 0)
        if ok.sum() > 10:
            order = np.argsort(wave[row][ok])
            resampled[i] = np.interp(grid, wave[row][ok][order], counts[row][ok][order],
                                     left=np.nan, right=np.nan)
    n_tested = n_missing = 0
    k = TWILIGHT_NEIGHBOURS
    for i, (w, wv) in enumerate(zip(w_rows, wave_rows)):
        if not np.any(np.isfinite(resampled[i])):
            continue
        dips = _dips(_narrow(w, wv), TWILIGHT_DIP_PCT)
        if not dips:
            continue
        neighbours = np.vstack([resampled[max(0, i - k):i], resampled[i + 1:i + k + 1]])
        with np.errstate(all='ignore'):
            ratio = resampled[i] / np.nanmedian(neighbours, axis=0)
        twi = _narrow(ratio, grid)
        good = np.isfinite(twi)
        if good.sum() < NARROW_WINDOW:
            continue
        twi_native = np.interp(wv, grid[good], twi[good], left=np.nan, right=np.nan)
        w_narrow = _narrow(w, wv)
        for dip in dips:
            depth, seen = np.nanmean(w_narrow[dip]), np.nanmean(twi_native[dip])
            if not (np.isfinite(depth) and np.isfinite(seen)):
                continue
            n_tested += 1
            n_missing += seen > 0.5 * depth
    if not n_tested:
        return {'WIDIPN': (0, f'W_i dips > {TWILIGHT_DIP_PCT:g}% tested against the twilight')}
    return {'WIDIPN': (n_tested, f'W_i dips > {TWILIGHT_DIP_PCT:g}% tested against the twilight'),
            'WIDIPTW': (round(n_missing / n_tested, 3),
                        'fraction of those the twilight does not show')}


def _ti_header(ti_values, n_fallback=0):
    """Header cards describing one benchside's fibre throughputs T_i (raw, before flattening)."""
    v = np.asarray(list(ti_values), dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    cards = {'TINFALL': (int(n_fallback), 'fibres given the benchside-median T_i')}
    if v.size < 3:
        return cards
    med = float(np.median(v))
    sigma = 1.4826 * float(np.median(np.abs(v - med)))
    n_out = int(np.sum(np.abs(v - med) > TI_OUTLIER_SIGMA * sigma)) if sigma > 0 else 0
    cards.update({
        'TIMED': (round(med, 5), 'median fibre throughput T_i'),
        'TIRMS': (round(float(np.sqrt(np.mean((v - med) ** 2))) / med * 100, 3),
                  'T_i RMS about the median, %'),
        'TIMAD': (round(sigma / med * 100, 3), 'T_i robust scatter 1.4826*MAD, %'),
        'TINOUT': (n_out, f'fibres > {TI_OUTLIER_SIGMA:g} robust sigma from median'),
    })
    return cards


def _provenance(smooth_models_file, recipe):
    """Primary-header cards for a corrections file: its recipe and the smooth models used.

    ``recipe`` is ``twilight`` (T_i from a twilight) or ``lamp_flat`` (lamp only).
    ``SMRCPHS`` is the smooth models' own recipe hash, so a corrections file made from
    out-of-date smooth models can be recognised.
    """
    cards = stamp_recipe({}, recipe)
    cards['SMTHFILE'] = os.path.basename(smooth_models_file)
    cards['SMRCPHS'] = (str(fits.getheader(smooth_models_file, 0).get('RCPHASH', 'none')),
                        'RCPHASH of the smooth models used')
    return cards


# ──────────────────────────────────────────────────────────────────────────────
# Branch B: Lamp-only fallback
# ──────────────────────────────────────────────────────────────────────────────

def compute_fibre_flat_lamp_only(smooth_models_file, output_dir):
    """Compute fibre-to-fibre flat from lamp smooth models only (fallback).

    For each benchside, computes the per-benchside median reference
    ``S̄_bs(λ)`` and forms ``C_i(λ) = smooth_i(λ) / S̄_bs(λ)``.

    Parameters
    ----------
    smooth_models_file : str
        Path to ``flat_smooth_models.fits``.
    output_dir : str
        Directory for the output corrections file.

    Returns
    -------
    corrections_file : str
        Path to ``fibre_flat_corrections.fits``.
    """
    # Reported to the user by assess_fibre_flat (and by reduce.py at the call).
    logger.info(
        "No twilight flat provided. Falling back to lamp-only fibre-to-fibre "
        "flat. Science cubes will contain artificial spatial illumination "
        "gradients from the lamp."
    )

    models = _load_smooth_models(smooth_models_file)
    corrections = {}

    # Group by channel for cross-bench diagnostics
    channel_refs = {}  # {channel: [(ext_name, common_wave, reference), ...]}

    for ext_name, data in models.items():
        channel = data['channel']
        smooth_arr = data['smooth']
        wave_arr = data['wave']
        fiber_ids = data['fiber_ids']

        if len(fiber_ids) == 0:
            logger.warning(f"No fibres for {ext_name}, skipping")
            continue

        # Compute per-benchside median reference
        common_wave, reference = _compute_benchside_reference(smooth_arr, wave_arr)
        if len(reference) == 0:
            logger.warning(f"Could not compute reference for {ext_name}, skipping")
            continue

        # Interpolate reference back onto each fibre's native grid
        # and compute C_i = smooth_i / S̄_bs (single interpolation)
        n_fibres, n_pix = smooth_arr.shape
        corr_arr = np.ones_like(smooth_arr)

        n_alive = 0
        ti_values = []   # per-fibre throughput: median of C_i where it is defined
        for i in range(n_fibres):
            w = wave_arr[i]
            s = smooth_arr[i]
            good = np.isfinite(w) & (w > 0)
            if np.sum(good) < 10:
                continue
            n_alive += 1

            # Interpolate reference onto this fibre's native grid
            ref_native = np.interp(w, common_wave, reference,
                                   left=np.nan, right=np.nan)

            # Compute correction where reference is reliable
            valid = (np.isfinite(ref_native) & (ref_native > MIN_REF_FLUX)
                     & np.isfinite(s) & (s > 0))
            corr_arr[i, valid] = s[valid] / ref_native[valid]
            corr_arr[i, ~valid] = 1.0
            if np.sum(valid) > 10:
                ti_values.append(np.median(corr_arr[i, valid]))

        # Clamp to safe range
        corr_arr = np.clip(corr_arr, CORRECTION_CLAMP[0], CORRECTION_CLAMP[1])

        corrections[ext_name] = {
            'fiber_ids': fiber_ids,
            'correction': corr_arr,
            'wave': wave_arr,
            'channel': channel,
            'bench': data['bench'],
            'side': data['side'],
            'n_ref': n_alive,
            'common_wave': common_wave,
            'reference': reference,
            # TODO: populate from lamp photon noise when available
            'correction_var': np.zeros_like(corr_arr),
            'header': {**_ti_header(ti_values), **_narrow_cards(corr_arr, wave_arr)},
        }

        # Collect for cross-bench diagnostics
        if channel not in channel_refs:
            channel_refs[channel] = []
        channel_refs[channel].append((ext_name, common_wave, reference))

        logger.info(f"  {ext_name}: C_i median={np.nanmedian(corr_arr):.4f} "
                    f"std={np.nanstd(corr_arr):.4f} "
                    f"n_ref={n_alive}")

    # Cross-bench diagnostic checks
    _cross_bench_diagnostic(channel_refs)

    # Write corrections FITS
    output_path = os.path.join(output_dir, 'fibre_flat_corrections.fits')
    _write_corrections_fits(corrections, output_path, method='lamp_only',
                            header_extra={'FFSHAPE': ('lamp', 'colour-shape source (no twilight)'),
                                          'WSHAPE': ('lamp', 'colour shape W_i actually used'),
                                          'FFVER': (FFVER, 'fibre-flat version'),
                                          **_provenance(smooth_models_file, 'lamp_flat')})
    return output_path


# ──────────────────────────────────────────────────────────────────────────────
# Branch A: Twilight + Lamp
# ──────────────────────────────────────────────────────────────────────────────

def _twilight_cache_key(twilight_file, p2p_map_file):
    """What a cached twilight reduction must match to be reused: recipe, input, pixel flat."""
    st = os.stat(p2p_map_file)
    run = run_extraction_method()
    return {'rcphash': recipe_hash('twilight'), 'source': os.path.basename(twilight_file),
            'pixmap': os.path.basename(p2p_map_file), 'pixmap_size': st.st_size,
            'pixmap_mtime': round(st.st_mtime, 3),
            'extraction': list(run) if run is not None else None}


def _reduce_one_twilight(twilight_file, p2p_map_file, twi_dir, trace_dir, arc_soln,
                         slow_bias, fast_bias, edge_bias, mastercalib_trace_dir):
    """Reduce one twilight to a wavelength-calibrated extraction pickle (reused if current)."""
    # Imported here: reduce imports this module at its top (circular import).
    from llamas_pyjamas.reduce import (apply_flat_field_correction,
                                       run_extraction, correct_wavelengths)

    stem = os.path.splitext(os.path.basename(twilight_file))[0]
    pkl = os.path.join(twi_dir, f'{stem}_twilight.pkl')
    sidecar = pkl.replace('.pkl', '.json')
    key = _twilight_cache_key(twilight_file, p2p_map_file)
    if os.path.exists(pkl) and os.path.exists(sidecar):
        with open(sidecar) as fh:
            if json.load(fh) == key:
                logger.info(f"Twilight: reusing {os.path.basename(pkl)}")
                return pkl

    logger.info(f"Reducing twilight flat: {twilight_file}")
    corrected_file, _ = apply_flat_field_correction(twilight_file, [p2p_map_file], twi_dir)
    if corrected_file is None:
        raise RuntimeError(f"Failed to apply the pixel flat to {os.path.basename(twilight_file)}")
    extraction_file = run_extraction(
        corrected_file, twi_dir, slow_bias=slow_bias, fast_bias=fast_bias,
        trace_dir=trace_dir, mastercalib_trace_dir=mastercalib_trace_dir,
        remove_cosmic_rays=False, edge_bias=edge_bias, recipe='twilight')
    extraction_path = os.path.join(twi_dir, extraction_file)
    extraction_dict, primary_hdr = correct_wavelengths(extraction_path, soln=arc_soln)
    primary_hdr = primary_hdr if primary_hdr is not None else fits.Header()
    stamp_recipe(primary_hdr, 'twilight')
    primary_hdr['TWIFILE'] = (os.path.basename(twilight_file), 'Twilight flat')
    save_extractions(extraction_dict['extractions'], primary_header=primary_hdr,
                     savefile=os.path.basename(pkl), save_dir=twi_dir)
    with open(sidecar, 'w') as fh:
        json.dump(key, fh)
    write_recipe_sidecar(pkl, primary_hdr)
    # The uncalibrated pickle and the flat-divided frame are only intermediates.
    for path in (extraction_path, corrected_file):
        if path and os.path.abspath(path) != os.path.abspath(pkl) and os.path.exists(path):
            os.remove(path)
    logger.info(f"Twilight reduced: {os.path.basename(pkl)}")
    return pkl


def reduce_twilights(twilight_by_colour, p2p_map_file, trace_dir, arc_soln, slow_bias,
                     output_dir, fast_bias=None, edge_bias=None, mastercalib_trace_dir=None):
    """Reduce each distinct twilight flat once; return ``{colour: calibrated pickle}``.

    One reduction feeds both uses of the twilight: the per-fibre ``relative_throughput``
    the RSS is divided by (``reduce.twilight_throughputs``) and the fibre flat's T_i
    (:func:`compute_fibre_flat_twilight`), so the two always come from the same frame,
    reduced the same way. Each frame gets the pixel flat, is extracted with the
    ``twilight`` recipe (no cosmic-ray cleaning) and wavelength-calibrated. The pickle,
    ``<output_dir>/twilight/<stem>_twilight.pkl``, is reused while its sidecar
    ``.json`` matches the recipe, the frame and the pixel flat.

    ``twilight_by_colour`` is ``{colour: path or None}`` (``reduce.resolve_twilight_files``);
    colours without a twilight are left out of the result.
    """
    twi_dir = os.path.join(output_dir, 'twilight')
    os.makedirs(twi_dir, exist_ok=True)
    reduced, out = {}, {}
    for colour, path in twilight_by_colour.items():
        if not path or not os.path.exists(path):
            continue
        if path not in reduced:
            reduced[path] = _reduce_one_twilight(path, p2p_map_file, twi_dir, trace_dir,
                                                 arc_soln, slow_bias, fast_bias, edge_bias,
                                                 mastercalib_trace_dir)
        out[colour] = reduced[path]
    return out


def load_twilights(twilight_pkls):
    """Merge the reduced twilights into one extraction dict, each camera from its colour's file.

    ``twilight_pkls`` is ``{colour: pickle}`` from :func:`reduce_twilights`. Returns the dict
    :func:`compute_fibre_flat_twilight` takes, or None when there are no twilights.
    """
    by_file = defaultdict(list)
    for colour, pkl in twilight_pkls.items():
        by_file[pkl].append(colour)
    exts, metas, primary = [], [], None
    for pkl, colours in by_file.items():
        twi = ExtractLlamas.loadExtraction(pkl)
        check_recipe(twi.get('primary_header'), 'twilight', what=os.path.basename(pkl))
        primary = twi.get('primary_header', primary)
        for ext, meta in zip(twi['extractions'], twi['metadata']):
            if meta['channel'] in colours:
                exts.append(ext)
                metas.append(meta)
    if not exts:
        return None
    return {'extractions': exts, 'metadata': metas, 'primary_header': primary}


_DEFAULT_POLY_ORDER = {'blue': 4, 'green': 3, 'red': 2}
_EXPECTED_BENCHSIDES = 8  # 4 benches × 2 sides per channel


def _remove_twilight_gradient(integrals_dict, channel, poly_order=None):
    """Remove large-scale spatial gradient from twilight fibre integrals.

    The twilight sky has a spatial gradient (Rayleigh scattering, strongest
    in blue).  Because LLAMAS routes different IFU spatial blocks to
    different benches, this gradient appears as bench-to-bench offsets in
    the raw integrals.

    This function reconstructs the integrals as a 2D IFU image, fits a
    low-order polynomial surface, and divides by the model so that only
    true fibre-to-fibre throughput variations remain.

    Parameters
    ----------
    integrals_dict : dict
        ``{(benchside_str, fiber_id): raw_integral}`` — all fibres across
        all benchsides for one colour channel.
    channel : str
        Channel name (for logging).
    poly_order : int, dict, or None, optional
        Polynomial order for the 2D surface fit.
        - ``None``  → use channel-specific defaults (blue=4, green=3, red=2).
        - ``int``   → use that order for every channel.
        - ``dict``  → ``{'blue': N, 'green': M, 'red': P}``; falls back to 2
          if the channel is absent.
        If >2 benchsides are missing twilight data, the order is automatically
        reduced to 1 (a simple tilt) to avoid oscillation in the spatial gaps.

    Returns
    -------
    corrected : dict
        Same structure as *integrals_dict* with gradient removed.
    diagnostics : dict or None
        Diagnostic data for saving/plotting, or None if gradient
        removal was skipped.
    unmapped_keys : set
        Set of ``(benchside_str, fiber_id)`` keys that were absent from
        FiberMap_LUT and had the benchside-median correction applied.
    """
    # ── Resolve polynomial order ──
    if poly_order is None:
        resolved_order = _DEFAULT_POLY_ORDER.get(channel, 2)
    elif isinstance(poly_order, dict):
        resolved_order = poly_order.get(channel, 2)
    else:
        resolved_order = int(poly_order)

    # ── Dynamic order reduction when spatial coverage has large holes ──
    represented_benchsides = len({bs for (bs, fid) in integrals_dict.keys()})
    missing_benchsides = _EXPECTED_BENCHSIDES - represented_benchsides
    if missing_benchsides > 2 and resolved_order > 1:
        logger.warning(
            f"Twilight gradient removal for {channel}: "
            f"{missing_benchsides} benchsides missing twilight data — "
            f"reducing poly_order from {resolved_order} to 1 to avoid "
            f"polynomial oscillation in spatial gaps"
        )
        resolved_order = 1

    unmapped_keys = set()

    if not integrals_dict:
        logger.warning(f"Twilight gradient removal for {channel}: "
                       f"no integrals provided, skipping")
        return integrals_dict, None, unmapped_keys

    # ── 1. Map fibres to IFU positions ──
    keys = []
    x_list = []
    y_list = []
    flux_list = []
    for (bs, fid), integral in integrals_dict.items():
        x, y = FiberMap_LUT(bs, fid)
        if x == -1 and y == -1:
            logger.debug(f"  {channel}: fibre ({bs}, {fid}) not in LUT, "
                         f"skipping for gradient fit")
            continue
        keys.append((bs, fid))
        x_list.append(float(x))
        y_list.append(float(y))
        flux_list.append(float(integral))

    n_total = len(keys)
    if n_total < 10:
        logger.warning(f"Twilight gradient removal for {channel}: "
                       f"too few fibres ({n_total}) for gradient fit, "
                       f"skipping gradient removal")
        return integrals_dict, None, unmapped_keys

    x_arr = np.array(x_list)
    y_arr = np.array(y_list)
    flux_arr = np.array(flux_list)

    # ── 2. Per-bench pre-normalisation ──
    # Scale every benchside median to the channel-wide reference level BEFORE
    # the polynomial fit, so camera-to-camera bias-pedestal offsets (a "brick
    # wall" pattern) do not distort the sky-gradient surface.
    bs_arr = np.array([bs for bs, fid in keys])
    unique_benchsides = np.unique(bs_arr)
    bs_medians = {}
    for bs in unique_benchsides:
        bs_mask = bs_arr == bs
        med = float(np.nanmedian(flux_arr[bs_mask]))
        bs_medians[bs] = med if med > 0 else 1.0

    # Median of per-benchside medians (resistant to unequal fibre counts)
    channel_ref = float(np.nanmedian(list(bs_medians.values()))) or 1.0

    # Per-fibre scale: brings every benchside to channel_ref
    norm_scale = np.array([channel_ref / bs_medians[bs] for bs in bs_arr])
    flux_arr_norm = flux_arr * norm_scale

    logger.info(
        f"Twilight gradient {channel}: per-bench pre-normalisation scales: "
        + ", ".join(f"{bs}={channel_ref / bs_medians[bs]:.3f}"
                    for bs in sorted(unique_benchsides))
    )

    # ── 3. Sigma-clip outliers (on normalised data) ──
    clipped = sigma_clip(flux_arr_norm, sigma=3, maxiters=2)
    good = ~clipped.mask
    n_clipped = int(np.sum(clipped.mask))

    if np.sum(good) < 10:
        logger.warning(f"Twilight gradient removal for {channel}: "
                       f"too few fibres ({np.sum(good)}) after sigma-clip, "
                       f"skipping gradient removal")
        return integrals_dict, None, unmapped_keys

    # ── 4. Normalise coordinates to [-1, 1] for numerical stability ──
    x_min, x_max = x_arr[good].min(), x_arr[good].max()
    y_min, y_max = y_arr[good].min(), y_arr[good].max()
    x_span = x_max - x_min if x_max > x_min else 1.0
    y_span = y_max - y_min if y_max > y_min else 1.0
    x_norm = 2.0 * (x_arr - x_min) / x_span - 1.0
    y_norm = 2.0 * (y_arr - y_min) / y_span - 1.0

    # ── 5. Fit 2D polynomial surface to normalised integrals ──
    # polyvander2d builds the Vandermonde matrix for terms up to
    # x^resolved_order * y^resolved_order.  For order=2: 1, x, y, x², xy, y²,
    # plus cross terms which we trim via column selection to keep only terms
    # with total degree <= resolved_order.
    vander_full = polyvander2d(x_norm[good], y_norm[good],
                               [resolved_order, resolved_order])
    # Select columns where total degree <= resolved_order
    col_mask = []
    for ix in range(resolved_order + 1):
        for iy in range(resolved_order + 1):
            if ix + iy <= resolved_order:
                col_mask.append(ix * (resolved_order + 1) + iy)
    vander = vander_full[:, col_mask]

    coeffs, residuals, rank, sv = np.linalg.lstsq(vander, flux_arr_norm[good],
                                                    rcond=None)

    # ── 6. Evaluate model at ALL fibre positions ──
    vander_all_full = polyvander2d(x_norm, y_norm,
                                    [resolved_order, resolved_order])
    vander_all = vander_all_full[:, col_mask]
    model = vander_all @ coeffs

    # ── 7. Divide normalised integrals by gradient model ──
    # corrected values are in the normalised domain (all benchsides at
    # channel_ref level).  Downstream Pass 2 multiplies by lamp_offset to
    # restore the correct absolute inter-benchside throughput scale.
    corrected = {}
    for i, key in enumerate(keys):
        if model[i] > 0:
            corrected[key] = flux_arr_norm[i] / model[i]
        else:
            logger.warning(f"  {channel}: gradient model <= 0 at fibre "
                           f"{key}, keeping normalised integral")
            corrected[key] = flux_arr_norm[i]

    # ── Re-add fibres absent from FiberMap_LUT using benchside-median ──
    # Rather than keeping raw integrals (which preserve the spatial gradient),
    # apply the median gradient correction factor of the fibre's own benchside.
    benchside_corr_factors = {}
    for (bs, fid), val in corrected.items():
        orig = integrals_dict.get((bs, fid), val)
        if orig > 0:
            benchside_corr_factors.setdefault(bs, []).append(val / orig)
    benchside_median_factor = {
        bs: np.nanmedian(factors)
        for bs, factors in benchside_corr_factors.items()
        if factors
    }

    for key, val in integrals_dict.items():
        if key not in corrected:
            bs, fid = key
            factor = benchside_median_factor.get(bs, 1.0)
            corrected[key] = val * factor
            unmapped_keys.add(key)
            logger.debug(
                f"  {channel}: unmapped fibre ({bs}, {fid}) — applied "
                f"benchside-median correction factor {factor:.4f}"
            )

    # ── 7. Log diagnostics ──
    coeff_labels = []
    for ix in range(resolved_order + 1):
        for iy in range(resolved_order + 1):
            if ix + iy <= resolved_order:
                if ix == 0 and iy == 0:
                    coeff_labels.append('const')
                elif ix == 1 and iy == 0:
                    coeff_labels.append('x')
                elif ix == 0 and iy == 1:
                    coeff_labels.append('y')
                elif ix == 2 and iy == 0:
                    coeff_labels.append('x2')
                elif ix == 1 and iy == 1:
                    coeff_labels.append('xy')
                elif ix == 0 and iy == 2:
                    coeff_labels.append('y2')
                else:
                    coeff_labels.append(f'x{ix}y{iy}')

    # Normalise coefficients for display (relative to constant term)
    norm_coeffs = coeffs / coeffs[0] if coeffs[0] != 0 else coeffs
    coeff_str = ', '.join(f'{lbl}={c:+.4f}' for lbl, c in
                          zip(coeff_labels, norm_coeffs))

    model_good = model[good]
    ptp = (model_good.max() - model_good.min()) / np.mean(model_good) * 100

    # Three-stage scatter: raw → per-bench normalised → gradient corrected
    scatter_raw    = np.std(flux_arr)      / np.median(flux_arr)      * 100
    scatter_before = np.std(flux_arr_norm) / np.median(flux_arr_norm) * 100
    corr_values = np.array([corrected[k] for k in keys])
    scatter_after = np.std(corr_values) / np.median(corr_values) * 100

    logger.info(f"Twilight gradient removal for {channel} channel:")
    logger.info(f"  Fitted surface (order {resolved_order}): {coeff_str}")
    logger.info(f"  Gradient peak-to-peak: {ptp:.1f}% of mean")
    logger.info(f"  Sigma-clipped {n_clipped}/{n_total} fibres")
    logger.info(f"  Scatter: raw={scatter_raw:.1f}% → "
                f"per-bench normalised={scatter_before:.1f}% → "
                f"gradient corrected={scatter_after:.1f}%")
    if unmapped_keys:
        logger.info(f"  Unmapped fibres (benchside-median applied): {len(unmapped_keys)}")

    # Corrected values deliberately stay at the per-bench-normalised scale (no
    # rescaling to the raw median): Pass 2 applies the lamp inter-benchside offsets.

    diagnostics = {
        'x': x_arr,
        'y': y_arr,
        'raw': flux_arr_norm,   # show normalised (detector-offset-free) for plot Column 1
        'raw_unnorm': flux_arr, # original (brick-wall) for reference if needed
        'model': model,
        'corrected': corr_values,
        'keys': keys,
        'coeffs': coeffs,
        'coeff_labels': coeff_labels,
        'poly_order': resolved_order,
        'good': good,
        'ptp_pct': ptp,
        'scatter_raw': scatter_raw,
        'scatter_before': scatter_before,
        'scatter_after': scatter_after,
        'n_clipped': n_clipped,
        'x_min': x_min, 'x_max': x_max,
        'y_min': y_min, 'y_max': y_max,
        'bs_medians': bs_medians,
        'channel_ref': channel_ref,
    }

    return corrected, diagnostics, unmapped_keys


def _save_gradient_model(gradient_diagnostics, output_dir):
    """Save the twilight gradient model to a multi-extension FITS file.

    Parameters
    ----------
    gradient_diagnostics : dict
        ``{channel: diagnostics_dict}`` from ``_remove_twilight_gradient()``.
    output_dir : str
        Directory for the output file.
    """
    output_path = os.path.join(output_dir, 'twilight_gradient_model.fits')

    primary = fits.PrimaryHDU()
    primary.header['DATE'] = (datetime.now().isoformat(), 'File creation date')
    primary.header['NCHAN'] = (len(gradient_diagnostics), 'Number of channels')
    primary.header['HISTORY'] = 'Twilight gradient model for fibre flat fielding'
    hdul = fits.HDUList([primary])

    for channel, diag in gradient_diagnostics.items():
        poly_order = diag['poly_order']
        coeffs = diag['coeffs']
        coeff_labels = diag['coeff_labels']

        # Normalise coefficients for display
        norm_coeffs = coeffs / coeffs[0] if coeffs[0] != 0 else coeffs

        # ── Coefficient table ──
        max_label_len = max(len(lbl) for lbl in coeff_labels)
        cols = [
            fits.Column(name='LABEL', format=f'{max_label_len}A',
                        array=np.array(coeff_labels)),
            fits.Column(name='VALUE', format='D', array=coeffs),
            fits.Column(name='NORM_VALUE', format='D', array=norm_coeffs),
        ]
        coeff_tbl = fits.BinTableHDU.from_columns(cols)
        coeff_tbl.header['EXTNAME'] = f'{channel.upper()}_COEFF'
        coeff_tbl.header['CHANNEL'] = channel
        coeff_tbl.header['POLYORD'] = (poly_order, 'Polynomial order')
        coeff_tbl.header['PTP_PCT'] = (diag['ptp_pct'],
                                       'Gradient peak-to-peak %')
        coeff_tbl.header['SCATRAW'] = (diag.get('scatter_raw', float('nan')),
                                       'Scatter of raw integrals (pre-normalisation) %')
        coeff_tbl.header['SCATBEF'] = (diag['scatter_before'],
                                       'Scatter after per-bench normalisation %')
        coeff_tbl.header['SCATAFT'] = (diag['scatter_after'],
                                       'Scatter after gradient removal %')
        coeff_tbl.header['NCLIP'] = (diag['n_clipped'],
                                     'Number of sigma-clipped fibres')
        coeff_tbl.header['NFIBRES'] = (len(diag['x']),
                                       'Total fibres in fit')
        hdul.append(coeff_tbl)

        # ── Per-fibre data table ──
        keys = diag['keys']
        benchsides = np.array([k[0] for k in keys])
        fiber_ids = np.array([k[1] for k in keys], dtype=np.int32)
        max_bs_len = max(len(bs) for bs in benchsides) if len(benchsides) > 0 else 3

        cols = [
            fits.Column(name='BENCHSIDE', format=f'{max_bs_len}A',
                        array=benchsides),
            fits.Column(name='FIBER_ID', format='J', array=fiber_ids),
            fits.Column(name='X', format='D', array=diag['x']),
            fits.Column(name='Y', format='D', array=diag['y']),
            fits.Column(name='RAW', format='D', array=diag['raw']),
            fits.Column(name='MODEL', format='D', array=diag['model']),
            fits.Column(name='CORRECTED', format='D', array=diag['corrected']),
            fits.Column(name='USED_IN_FIT', format='L',
                        array=diag['good'].astype(bool)),
        ]
        fibre_tbl = fits.BinTableHDU.from_columns(cols)
        fibre_tbl.header['EXTNAME'] = f'{channel.upper()}_FIBRES'
        fibre_tbl.header['CHANNEL'] = channel
        hdul.append(fibre_tbl)

    hdul.writeto(output_path, overwrite=True)
    logger.info(f"Twilight gradient model written: {output_path} "
                f"({len(hdul) - 1} extensions)")


def _plot_fibre_flat_diagnostic(gradient_diagnostics, t_i_all, models,
                                channel_groups, output_dir):
    """Generate a multi-panel IFU hex-map diagnostic plot.

    Layout: one row per channel, 4 columns:
    1. Raw twilight integrals
    2. Fitted gradient surface
    3. Corrected integrals
    4. T_i per fibre

    Parameters
    ----------
    gradient_diagnostics : dict
        ``{channel: diagnostics_dict}`` from ``_remove_twilight_gradient()``.
    t_i_all : dict
        ``{ext_name: {fid: t_i_value}}`` from Pass 2.
    models : dict
        Smooth models dict (for fiber_ids and bench/side metadata).
    channel_groups : dict
        ``{channel: [ext_name, ...]}``
    output_dir : str
        Directory for the output plot.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import RegularPolygon
    from matplotlib.colors import Normalize

    channel_order = ['blue', 'green', 'red']
    channels = [ch for ch in channel_order if ch in gradient_diagnostics]
    if not channels:
        logger.warning("No gradient diagnostics to plot")
        return

    n_rows = len(channels)
    fig, axes = plt.subplots(n_rows, 4, figsize=(22, 5.5 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    col_titles = ['Raw Twilight Integrals', 'Fitted Gradient Surface',
                  'Corrected Integrals', 'T_i (Spatial Throughput)']

    for row_idx, channel in enumerate(channels):
        diag = gradient_diagnostics[channel]
        x = diag['x']
        y = diag['y']
        raw = diag['raw']
        model_vals = diag['model']
        corrected = diag['corrected']
        good = diag['good']

        # Compute hex size from fibre spacing
        x_sorted = np.sort(np.unique(x))
        if len(x_sorted) > 1:
            hex_size = np.nanmedian(np.diff(x_sorted)) / 1.5
        else:
            hex_size = 0.5

        # Build T_i array at same positions
        keys = diag['keys']
        ti_vals = np.ones(len(keys))
        for i, (bs, fid) in enumerate(keys):
            # Find which ext_name this benchside belongs to
            for ext_name in channel_groups.get(channel, []):
                if (f"{models[ext_name]['bench']}{models[ext_name]['side']}"
                        == bs):
                    ti_vals[i] = t_i_all.get(ext_name, {}).get(fid, 1.0)
                    break

        # Data for each column
        datasets = [raw, model_vals, corrected, ti_vals]

        # Shared scale for columns 1 and 3 (raw & corrected)
        shared_vmin = min(np.nanmin(raw), np.nanmin(corrected))
        shared_vmax = max(np.nanmax(raw), np.nanmax(corrected))

        for col_idx, data in enumerate(datasets):
            ax = axes[row_idx, col_idx]

            if col_idx in (0, 2):
                # Sequential colormap, shared scale
                cmap = matplotlib.colormaps['viridis']
                vmin, vmax = shared_vmin, shared_vmax
            elif col_idx == 1:
                # Diverging around mean for gradient surface
                cmap = matplotlib.colormaps['RdBu_r']
                mean_val = np.nanmean(data)
                dev = max(abs(data.max() - mean_val),
                          abs(data.min() - mean_val))
                vmin, vmax = mean_val - dev, mean_val + dev
            else:
                # T_i: diverging colourmap centred on 1.0.
                # Use 95th-percentile absolute deviation so that a small number of
                # outlier fibres do not compress all real variation into a tiny
                # colour range.
                cmap = matplotlib.colormaps['RdBu_r']
                dev = float(np.nanpercentile(np.abs(data - 1.0), 95))
                dev = max(dev, 0.05)   # guarantee at least ±5% range
                vmin, vmax = 1.0 - dev, 1.0 + dev

            norm = Normalize(vmin=vmin, vmax=vmax)

            for i in range(len(x)):
                if np.isnan(data[i]):
                    continue
                color = cmap(norm(data[i]))
                hex_patch = RegularPolygon(
                    (x[i], y[i]), numVertices=6, radius=hex_size,
                    orientation=np.pi / 6,
                    facecolor=color, edgecolor='none', linewidth=0.2)
                ax.add_patch(hex_patch)

            # Mark sigma-clipped fibres in column 1
            if col_idx == 0:
                clipped_mask = ~good
                if np.any(clipped_mask):
                    ax.scatter(x[clipped_mask], y[clipped_mask],
                               marker='x', c='red', s=15, linewidths=0.8,
                               zorder=5)

            ax.set_xlim(x.min() - 2 * hex_size, x.max() + 2 * hex_size)
            ax.set_ylim(y.min() - 2 * hex_size, y.max() + 2 * hex_size)
            ax.set_aspect('equal')

            # Colorbar
            sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
            if col_idx == 3:
                cbar.set_label('T_i')

            # Titles
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=11)

            # Row label
            if col_idx == 0:
                ax.set_ylabel(
                    f'{channel.upper()}\n'
                    f'raw={diag.get("scatter_raw", diag["scatter_before"]):.1f}%'
                    f' → norm={diag["scatter_before"]:.1f}%'
                    f' → final={diag["scatter_after"]:.1f}%',
                    fontsize=10)

            # Annotation for gradient column
            if col_idx == 1:
                coeff_summary = ', '.join(
                    f'{lbl}: {c / diag["coeffs"][0]:+.3f}'
                    for lbl, c in zip(diag['coeff_labels'][1:],
                                      diag['coeffs'][1:])
                    if lbl in ('x', 'y'))
                ax.text(0.02, 0.02,
                        f'PtP: {diag["ptp_pct"]:.1f}%\n{coeff_summary}',
                        transform=ax.transAxes, fontsize=8,
                        verticalalignment='bottom',
                        bbox=dict(boxstyle='round,pad=0.3',
                                  facecolor='white', alpha=0.8))

            ax.tick_params(labelsize=7)

    fig.suptitle('Fibre Flat Diagnostic: Twilight Gradient Removal',
                 fontsize=14, fontweight='bold', y=1.01)
    fig.tight_layout()

    output_path = os.path.join(output_dir, 'fibre_flat_diagnostic.png')
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"Fibre flat diagnostic plot saved: {output_path}")


def _compute_lamp_benchside_offsets(models):
    """Compute per-benchside throughput offset relative to channel median from lamp.

    Used as a fallback ``T_i`` value for benchsides that lack twilight data.
    The lamp already encodes the inter-bench throughput ratio in the relative
    levels of each benchside's median reference spectrum ``S̄_bs``.

    Parameters
    ----------
    models : dict
        ``{ext_name: data}`` as returned by ``_load_smooth_models``.

    Returns
    -------
    dict
        ``{ext_name: offset_scalar}`` where *offset_scalar* is the scalar
        ratio ``median(S̄_bs) / median(channel_S̄)`` — values above 1.0 mean
        brighter-than-average bench, below 1.0 means dimmer.  Benchsides
        that cannot be computed default to 1.0.
    """
    # Group by channel
    channel_groups = {}
    for ext_name, data in models.items():
        channel_groups.setdefault(data['channel'], []).append(ext_name)

    offsets = {}

    for channel, ext_names in channel_groups.items():
        # Compute per-benchside reference on its common grid
        bs_refs = []  # [(ext_name, common_wave, reference), ...]
        for ext_name in ext_names:
            data = models[ext_name]
            common_wave, reference = _compute_benchside_reference(
                data['smooth'], data['wave'])
            if len(reference) > 0:
                bs_refs.append((ext_name, common_wave, reference))

        if len(bs_refs) < 2:
            # Can't compute a channel median — all offsets default to 1.0
            for ext_name in ext_names:
                offsets[ext_name] = 1.0
            continue

        # Resample all references onto the widest common grid
        all_waves = [w for _, w, _ in bs_refs]
        w_min = min(w.min() for w in all_waves)
        w_max = max(w.max() for w in all_waves)
        n_pts  = max(len(w) for w in all_waves)
        grid   = np.linspace(w_min, w_max, n_pts)

        resampled = []
        for name, w, r in bs_refs:
            rs = np.interp(grid, w, r, left=np.nan, right=np.nan)
            resampled.append(rs)

        stack = np.array(resampled)  # shape (n_benchsides, n_pts)
        channel_median = np.nanmedian(stack, axis=0)

        for i, (ext_name, _, _) in enumerate(bs_refs):
            valid = (np.isfinite(resampled[i])
                     & np.isfinite(channel_median)
                     & (channel_median > MIN_REF_FLUX))
            if np.sum(valid) >= 10:
                offset = float(np.nanmedian(
                    resampled[i][valid] / channel_median[valid]))
            else:
                offset = 1.0
                logger.warning(
                    f"_compute_lamp_benchside_offsets: {ext_name} "
                    f"has <10 valid overlap pixels with channel median; "
                    f"defaulting offset to 1.0"
                )
            offsets[ext_name] = offset
            logger.debug(
                f"_compute_lamp_benchside_offsets: {ext_name} lamp offset={offset:.4f}"
            )

        # Fill in any ext_names not in bs_refs (empty benchsides)
        for ext_name in ext_names:
            offsets.setdefault(ext_name, 1.0)

    return offsets


def _shape_label(n_twilight, n_fibres):
    """WSHAPE value: 'twilight', 'lamp', or 'mixed' (some fibres on each)."""
    if n_twilight == 0:
        return 'lamp'
    return 'twilight' if n_twilight == n_fibres else 'mixed'


def _running_median_valid(values, window):
    """Running median over the valid (finite) samples only, in sample order."""
    out = np.full_like(values, np.nan, dtype=float)
    ok = np.isfinite(values)
    if ok.sum() > window:
        out[ok] = median_filter(values[ok], window, mode='nearest')
    elif ok.any():
        out[ok] = np.median(values[ok])
    return out


def _ti_window(wave_arr, channel, integration_range):
    """The T_i integration window: the configured range, else the central 80% of the waves."""
    if integration_range and channel in integration_range:
        return tuple(integration_range[channel])
    all_valid_w = wave_arr[np.isfinite(wave_arr) & (wave_arr > 0)]
    if len(all_valid_w) == 0:
        return 0.0, np.inf
    w_range = np.max(all_valid_w) - np.min(all_valid_w)
    return np.min(all_valid_w) + 0.1 * w_range, np.max(all_valid_w) - 0.1 * w_range


def _twilight_shapes(twi_ext, fiber_ids, wave_arr, lamp_w, norm_window=(0.0, np.inf)):
    """Each fibre's colour shape W_i from the twilight, on the lamp model's pixels.

    ``twilight_i / median twilight of the benchside`` (the solar and telluric spectrum
    divide out), masked where the reference is faint or inside TWILIGHT_SHAPE_MASK, then a
    running median of TWILIGHT_SHAPE_WINDOW pixels. Where the twilight measures, W_i is the
    twilight's; across the masked bands and beyond the measured range it is interpolated
    from the twilight by pixel (linear across a gap, constant past an end). Normalised to
    mean 1 over ``norm_window`` (the T_i window, twilight wavelengths).

    Returns ``(w_arr, use_twilight)``: ``use_twilight[i]`` False for a fibre left on its
    lamp W_i (no twilight row, or under TWILIGHT_SHAPE_MIN_VALID of its pixels measured).
    """
    n_fibres = len(fiber_ids)
    w_out = np.array(lamp_w, dtype=float, copy=True)
    use = np.zeros(n_fibres, bool)
    row_of = live_row_index(twi_ext.counts.shape[0], getattr(twi_ext, 'dead_fibers', []) or [])
    rows = [row_of.get(int(fid)) for fid in fiber_ids]
    have = [i for i, r in enumerate(rows) if r is not None]
    if not have:
        return w_out, use
    tc_all = np.asarray(twi_ext.counts, float)[[rows[i] for i in have]]
    tw_all = np.asarray(twi_ext.wave, float)[[rows[i] for i in have]]
    tc_all = np.where(np.isfinite(tc_all) & (tc_all > 0), tc_all, np.nan)   # zero fill = no data
    common_wave, reference = _compute_benchside_reference(np.nan_to_num(tc_all), tw_all)
    if len(reference) == 0 or not np.any(np.isfinite(reference)):
        return w_out, use
    ref_peak = np.nanmax(median_filter(np.nan_to_num(reference), TWILIGHT_SHAPE_WINDOW,
                                       mode='nearest'))
    n_mismatch = 0
    for k, i in enumerate(have):
        tw, tc = tw_all[k], tc_all[k]
        lw = wave_arr[i]
        # Pixel space throughout: the correction is divided into the RSS column by column
        # (apply_fibre_flat_to_rss), and the twilight, lamp model and science share the
        # detector columns. Wavelengths (the twilight's own) only place the reference and
        # the masks: the lamp model's WAVE can be off by tens of A (blue 1A, oct26 night 1).
        if tc.size != lw.size:
            n_mismatch += 1
            continue
        ref = np.interp(tw, common_wave, reference, left=np.nan, right=np.nan)
        valid = (np.isfinite(tw) & (tw > 0) & np.isfinite(tc) & np.isfinite(ref)
                 & (ref > TWILIGHT_SHAPE_MIN_REF_FRAC * ref_peak))
        for lo, hi in TWILIGHT_SHAPE_MASK:
            valid &= ~((tw > lo) & (tw < hi))
        if valid.sum() < TWILIGHT_SHAPE_MIN_VALID * np.sum(np.isfinite(tw) & (tw > 0)):
            continue
        ratio = np.where(valid, tc / np.where(valid, ref, 1.0), np.nan)
        smooth = _running_median_valid(ratio, TWILIGHT_SHAPE_WINDOW)
        good_l = np.isfinite(lw) & (lw > 0)
        if good_l.sum() < 10:
            continue
        # Measured pixels take the twilight's value; unmeasured ones (masked bands, faint
        # edges) are interpolated from it by pixel (linear across a gap, constant past an
        # end). No lamp structure is borrowed: on oct26 the lamp shape had 2-4x excursions in
        # exactly those places (red 4A H2O bands, dichroic edges).
        pix = np.arange(lw.size)
        okv = valid & np.isfinite(smooth)
        if okv.sum() < 10:
            continue
        wi = np.array(lamp_w[i], dtype=float, copy=True)
        wi[good_l] = np.interp(pix[good_l], pix[okv], smooth[okv])
        # mean 1 over the measured pixels of the T_i window, so C_i = T_i x W_i carries T_i
        # there whatever the unmeasured edges (held constant) do
        nw = good_l & okv & (tw >= norm_window[0]) & (tw <= norm_window[1])
        m = np.nanmean(wi[nw]) if nw.sum() > 10 else np.nanmean(wi[good_l])
        if not (np.isfinite(m) and m > 0):
            continue
        w_out[i] = wi / m
        use[i] = True
    if n_mismatch:
        logger.warning(f"Twilight colour shape: {n_mismatch} fibre(s) whose twilight row length "
                       f"differs from the lamp model's keep the lamp shape")
    return w_out, use


def compute_fibre_flat_twilight(twilight_extractions, smooth_models_file,
                                output_dir, integration_range=None,
                                poly_order=None, header_extra=None, shape='twilight'):
    """Compute fibre-to-fibre flat: twilight throughput T_i x colour shape W_i.

    For each benchside:
    1. Integrate twilight flux per fibre to get spatial throughput ``T_i``, normalised by the
       channel's median of benchside medians. The twilight is used as it is: no gradient fit
       across the IFU and no lamp bench-side offsets (FFVER 4; the night-sky superflat refines
       the levels afterwards). A benchside with no twilight takes its lamp-derived offset.
    2. Compute the colour shape ``W_i(λ)``, normalised to mean 1.0:
       ``shape='twilight'`` (default): from the twilight itself (:func:`_twilight_shapes`),
       per fibre falling back to the lamp where the twilight is too thin;
       ``shape='lamp'``: ``smooth_i / S̄_bs`` of the lamp smooth models.
    3. Combine: ``C_i(λ) = T_i × W_i(λ)``.

    Parameters
    ----------
    twilight_extractions : dict
        Calibrated twilight extractions (from :func:`load_twilights`).
    smooth_models_file : str
        Path to ``flat_smooth_models.fits``.
    output_dir : str
        Directory for the output corrections file.
    integration_range : dict, optional
        Per-channel wavelength ranges for T_i integration:
        ``{'red': (w_min, w_max), ...}``.  Defaults to central 80%.
    poly_order : ignored
        Kept so old configs (``fibre_flat_poly_order``) still run; the gradient fit it set
        was removed in FFVER 4. A value other than None is reported once.

    Returns
    -------
    corrections_file : str
        Path to ``fibre_flat_corrections.fits``.
    """
    if shape not in FIBRE_FLAT_SHAPES:
        raise ValueError(f"fibre_flat_shape must be one of {FIBRE_FLAT_SHAPES}, not {shape!r}")
    logger.info(f"Computing fibre flat: twilight T_i, {shape} colour shape W_i")
    if poly_order is not None:
        logger.warning(f"fibre_flat_poly_order = {poly_order!r} is ignored: the twilight gradient "
                       f"fit was removed in FFVER 4 (the night-sky superflat sets the levels)")

    models = _load_smooth_models(smooth_models_file)
    shape_used = {}          # {ext_name: (n twilight-shape fibres, n fibres)}
    twi_extractions = twilight_extractions['extractions']
    twi_metadata = twilight_extractions['metadata']

    # Lamp-derived inter-bench offsets: ONLY the fallback T_i for a benchside with no usable
    # twilight. Twilight benchsides keep their own twilight level (FFVER 4).
    lamp_offsets = _compute_lamp_benchside_offsets(models)
    lamp_only_benchsides = set()  # ext_names with no twilight → use lamp offset

    # Build twilight lookup: (channel, bench, side) → ExtractLlamas
    twi_lookup = {}
    for ext, meta in zip(twi_extractions, twi_metadata):
        key = f"{meta['channel']}_{meta['bench']}_{meta['side']}"
        twi_lookup[key] = ext

    # ── Group models by channel for cross-benchside T_i computation ──
    channel_groups = {}  # {channel: [ext_name, ...]}
    for ext_name, data in models.items():
        channel_groups.setdefault(data['channel'], []).append(ext_name)

    # ══════════════════════════════════════════════════════════════════
    # Pass 1: Gather raw twilight integrals across ALL benchsides per channel.
    # ══════════════════════════════════════════════════════════════════
    channel_integrals = {}  # {channel: {(benchside_str, fid): integral}}

    for channel, ext_names in channel_groups.items():
        all_integrals = {}

        for ext_name in ext_names:
            data = models[ext_name]
            bench = data['bench']
            side = data['side']
            fiber_ids = data['fiber_ids']
            wave_arr = data['wave']
            benchside_str = f"{bench}{side}"

            if len(fiber_ids) == 0:
                continue

            twi_ext = twi_lookup.get(ext_name)
            if twi_ext is None:
                logger.info(f"No twilight extraction for {ext_name}; "
                            f"will use lamp-derived inter-bench offset as T_i")
                lamp_only_benchsides.add(ext_name)
                continue

            twi_counts = twi_ext.counts
            twi_wave = twi_ext.wave
            if twi_wave is None or twi_wave.shape[0] != twi_counts.shape[0]:
                logger.warning(f"  {ext_name}: twilight wave and counts rows differ; "
                               f"using the lamp-derived inter-bench offset as T_i")
                lamp_only_benchsides.add(ext_name)
                continue
            # Twilight rows are live-indexed (dead fibres absent); fiber_ids are
            # physical fibre ids, so look each one's row up.
            row_of = live_row_index(twi_counts.shape[0],
                                    getattr(twi_ext, 'dead_fibers', []) or [])

            # Determine integration window
            w_lo, w_hi = _ti_window(wave_arr, channel, integration_range)

            # Integrate twilight per fibre
            for fid in fiber_ids:
                row = row_of.get(int(fid))
                if row is None:
                    continue
                tw = twi_wave[row]
                tc = twi_counts[row]

                if tw is not None and np.any(np.isfinite(tw)):
                    # mean(valid) x N over the window: a zero-filled or non-finite sample
                    # must not count as zero flux, or a fibre with partial coverage gets a
                    # low T_i and is over-corrected. Needs >10 valid samples and >= half
                    # the window; otherwise the fibre gets the benchside median (pass 2).
                    no_data = ~np.isfinite(tc) | (tc == 0)
                    bi = band_integral(tc, tw, no_data, w_lo, w_hi)
                    if bi.n[0] > 10 and np.isfinite(bi.value[0]):
                        all_integrals[(benchside_str, fid)] = float(bi.value[0])

        channel_integrals[channel] = all_integrals
        logger.info(f"  {channel}: gathered {len(all_integrals)} twilight "
                    f"integrals across "
                    f"{sum(1 for en in ext_names if twi_lookup.get(en) is not None)} "
                    f"benchsides")

    # No gradient fit (FFVER 4): the integrals are used as measured. Nothing is interpolated
    # from neighbours, so no fibre gets MASK_UNMAPPED_FIBRE_INTERP here.
    all_unmapped_keys = set()

    # ══════════════════════════════════════════════════════════════════
    # Pass 2: Compute W_i (per benchside) and T_i (twilight integrals,
    #         normalised per channel), then combine.
    # ══════════════════════════════════════════════════════════════════
    corrections = {}
    channel_refs = {}
    t_i_all = {}  # {ext_name: {fid: t_i_value}} for diagnostics

    for ext_name, data in models.items():  # noqa: C901  (Pass 2 is intentionally long)
        channel = data['channel']
        bench = data['bench']
        side = data['side']
        smooth_arr = data['smooth']
        wave_arr = data['wave']
        fiber_ids = data['fiber_ids']

        if len(fiber_ids) == 0:
            logger.warning(f"No fibres for {ext_name}, skipping")
            continue

        # ── Compute per-benchside reference S̄_bs ──
        common_wave, reference = _compute_benchside_reference(
            smooth_arr, wave_arr)
        if len(reference) == 0:
            logger.warning(f"Could not compute reference for {ext_name}")
            continue

        n_fibres, n_pix = smooth_arr.shape
        corr_arr = np.ones_like(smooth_arr)

        # ── Compute W_i(λ) from lamp ──
        w_arr = np.ones_like(smooth_arr)
        n_alive = 0
        for i in range(n_fibres):
            w = wave_arr[i]
            s = smooth_arr[i]
            good = np.isfinite(w) & (w > 0)
            if np.sum(good) < 10:
                continue
            n_alive += 1

            ref_native = np.interp(w, common_wave, reference,
                                   left=np.nan, right=np.nan)
            valid = (np.isfinite(ref_native) & (ref_native > MIN_REF_FLUX)
                     & np.isfinite(s) & (s > 0))

            wi = np.ones_like(s)
            wi[valid] = s[valid] / ref_native[valid]
            wi[~valid] = 1.0

            valid_wi = wi[valid]
            if len(valid_wi) > 0:
                wi_mean = np.nanmean(valid_wi)
                if wi_mean > 0:
                    wi /= wi_mean

            w_arr[i] = wi

        # ── Twilight colour shape (lamp W_i kept for fibres the twilight cannot measure) ──
        n_twi_shape = 0
        if shape == 'twilight' and ext_name in twi_lookup:
            w_arr, use_twi = _twilight_shapes(
                twi_lookup[ext_name], fiber_ids, wave_arr, w_arr,
                norm_window=_ti_window(wave_arr, channel, integration_range))
            n_twi_shape = int(use_twi.sum())
            if n_twi_shape < len(fiber_ids):
                logger.info(f"  {ext_name}: {len(fiber_ids) - n_twi_shape} fibre(s) keep the "
                            f"lamp colour shape (twilight too thin)")
        elif shape == 'twilight':
            logger.info(f"  {ext_name}: no twilight; lamp colour shape W_i")
        shape_used[ext_name] = (n_twi_shape, len(fiber_ids))

        # ── Compute T_i from the twilight integrals ──
        benchside_str = f"{bench}{side}"
        channel_ints = channel_integrals.get(channel, {})
        this_bs_integrals = {fid: v for (bs, fid), v in channel_ints.items()
                             if bs == benchside_str}

        # Median-of-medians: compute per-benchside median first, then take the
        # median of those. This prevents benchsides with more alive fibres from
        # dominating the channel-wide reference level.
        _bs_buckets = {}
        for (bs, fid), val in channel_ints.items():
            _bs_buckets.setdefault(bs, []).append(val)
        _bs_med_values = [np.nanmedian(vals) for vals in _bs_buckets.values() if vals]
        all_channel_values = _bs_med_values  # kept for legacy length-check below

        if len(this_bs_integrals) > 0 and len(all_channel_values) > 0:
            # The twilight integral relative to the channel's median of benchside medians:
            # the twilight carries the real benchside levels itself (FFVER 4).
            median_integral = np.median(all_channel_values)
            if median_integral > 0:
                t_i = {fid: val / median_integral for fid, val in this_bs_integrals.items()}
            else:
                t_i = {fid: 1.0 for fid in this_bs_integrals}
            logger.info(f"  {ext_name}: T_i range "
                        f"[{min(t_i.values()):.3f}, {max(t_i.values()):.3f}] "
                        f"from {len(t_i)} fibres")
        else:
            # No twilight data — use lamp-derived inter-bench throughput offset
            lamp_offset = lamp_offsets.get(ext_name, 1.0)
            t_i = {fid: lamp_offset for fid in fiber_ids}
            lamp_only_benchsides.add(ext_name)
            logger.info(
                f"  {ext_name}: no valid twilight integrals; "
                f"falling back to lamp-derived inter-bench offset "
                f"T_i = {lamp_offset:.4f} (MASK_FLAT_LAMP_ONLY will be set)"
            )

        t_i_all[ext_name] = t_i

        # ── Combine C_i = T_i × W_i ──
        fid_to_row = {fid: idx for idx, fid in enumerate(fiber_ids)}
        fibre_flags = np.zeros(len(fiber_ids), dtype=np.int16)
        # Fibres without their own twilight integral (too little valid data) take the
        # benchside median T_i and are flagged, rather than a silent T_i = 1.0, which is
        # off by the benchside's own level.
        ti_fallback = float(np.median(list(t_i.values()))) if t_i else 1.0
        n_fallback = 0
        for fid in fiber_ids:
            idx = fid_to_row[fid]
            ti = t_i.get(fid)
            if ti is None:
                ti = ti_fallback
                n_fallback += 1
                fibre_flags[idx] |= MASK_FLAT_LAMP_ONLY
            corr_arr[idx] = ti * w_arr[idx]
            if ext_name in lamp_only_benchsides:
                fibre_flags[idx] |= MASK_FLAT_LAMP_ONLY
            if (benchside_str, fid) in all_unmapped_keys:
                fibre_flags[idx] |= MASK_UNMAPPED_FIBRE_INTERP

        if n_fallback and ext_name not in lamp_only_benchsides:
            logger.info(f"  {ext_name}: {n_fallback} fibre(s) without a usable twilight "
                        f"integral take the benchside median T_i = {ti_fallback:.4f} "
                        f"(flagged MASK_FLAT_LAMP_ONLY)")

        # Clamp
        corr_arr = np.clip(corr_arr, CORRECTION_CLAMP[0], CORRECTION_CLAMP[1])

        corrections[ext_name] = {
            'fiber_ids': fiber_ids,
            'correction': corr_arr,
            'wave': wave_arr,
            'channel': channel,
            'bench': bench,
            'side': side,
            'n_ref': n_alive,
            'common_wave': common_wave,
            'reference': reference,
            'fibre_flags': fibre_flags,
            # TODO: populate from twilight/lamp photon noise when available
            'correction_var': np.zeros_like(corr_arr),
            'header': {'WSHAPE': (_shape_label(*shape_used[ext_name]),
                                  'source of the colour shape W_i'),
                       'NWLAMP': (shape_used[ext_name][1] - shape_used[ext_name][0],
                                  'fibres with the lamp colour shape W_i'),
                       **_ti_header(t_i.values(),
                                    0 if ext_name in lamp_only_benchsides else n_fallback),
                       **_narrow_cards(w_arr, wave_arr),
                       **(_twilight_dip_cards(w_arr, wave_arr, fiber_ids, twi_lookup[ext_name])
                          if ext_name in twi_lookup else {})},
        }

        if channel not in channel_refs:
            channel_refs[channel] = []
        channel_refs[channel].append((ext_name, common_wave, reference))

        logger.info(f"  {ext_name}: C_i median={np.nanmedian(corr_arr):.4f} "
                    f"std={np.nanstd(corr_arr):.4f}")

    # ── Pass 2.5: Cross-bench T_i diagnostics per channel ──
    for channel, ext_names in channel_groups.items():
        logger.info(f"Cross-bench T_i diagnostic for {channel} channel:")
        logger.info(f"  {'Benchside':<12} {'N_fib':>6} {'median(T_i)':>12} "
                    f"{'std(T_i)':>10} {'min':>8} {'max':>8}")
        all_ti_values = []
        for ext_name in ext_names:
            if ext_name not in t_i_all:
                continue
            bs_str = f"{models[ext_name]['bench']}{models[ext_name]['side']}"
            ti_dict = t_i_all[ext_name]
            ti_vals = [ti_dict.get(fid, 1.0)
                       for fid in models[ext_name]['fiber_ids']
                       if fid in ti_dict]
            if ti_vals:
                all_ti_values.extend(ti_vals)
                logger.info(
                    f"  {bs_str:<12} {len(ti_vals):>6} "
                    f"{np.median(ti_vals):>12.4f} "
                    f"{np.std(ti_vals):>10.4f} "
                    f"{np.min(ti_vals):>8.4f} "
                    f"{np.max(ti_vals):>8.4f}")
            else:
                logger.info(f"  {bs_str:<12}      0  (no twilight data)")

        if all_ti_values:
            logger.info(
                f"  {'CHANNEL':<12} {len(all_ti_values):>6} "
                f"{np.median(all_ti_values):>12.4f} "
                f"{np.std(all_ti_values):>10.4f} "
                f"{np.min(all_ti_values):>8.4f} "
                f"{np.max(all_ti_values):>8.4f}")

    _cross_bench_diagnostic(channel_refs)

    # Record which benchsides fell back to the lamp-derived T_i (e.g. a colour
    # with no twilight flat), so the products document per-benchside provenance.
    lamp_fallback_str = ','.join(sorted(lamp_only_benchsides))
    twilight_benchsides = sorted(
        ext_name for ext_name in models if ext_name not in lamp_only_benchsides)
    if lamp_only_benchsides:
        # Shown to the user in assess_fibre_flat's summary, so only counted here.
        logger.warning(
            f"Twilight method: {len(lamp_only_benchsides)} benchside(s) used "
            f"lamp-only fallback T_i (no twilight data): {lamp_fallback_str}",
            extra={'summarised': True})
    else:
        logger.info("Twilight method: all benchsides used twilight T_i")

    n_twi = sum(a for a, _ in shape_used.values())
    n_all = sum(b for _, b in shape_used.values())
    lamp_shape_bs = sorted(e for e, (a, _) in shape_used.items() if a == 0)
    if shape == 'twilight' and lamp_shape_bs:
        logger.warning(f"Twilight colour shape: {len(lamp_shape_bs)} benchside(s) kept the lamp "
                       f"W_i (no usable twilight): {','.join(lamp_shape_bs)}",
                       extra={'summarised': True})
    output_path = os.path.join(output_dir, 'fibre_flat_corrections.fits')
    _write_corrections_fits(
        corrections, output_path, method='twilight',
        header_extra={'FFSHAPE': (shape, 'requested colour-shape source (fibre_flat_shape)'),
                      'WSHAPE': (_shape_label(n_twi, n_all), 'colour shape W_i actually used'),
                      'NWLAMP': (n_all - n_twi, 'fibres with the lamp colour shape W_i'),
                      'FFVER': (FFVER, 'fibre-flat version'),
                      **_provenance(smooth_models_file, 'twilight'),
                      'LAMPONLY': (lamp_fallback_str,
                                   'benchsides using lamp-only T_i fallback'),
                      'NTWIBS': (len(twilight_benchsides),
                                 'n benchsides using twilight T_i'),
                      **(header_extra or {})},
        lamp_only_benchsides=lamp_only_benchsides)
    return output_path


# ──────────────────────────────────────────────────────────────────────────────
# Application to science RSS
# ──────────────────────────────────────────────────────────────────────────────

def apply_fibre_flat_to_rss(rss_file, corrections_file, output_file=None, stats=None):
    """Apply fibre-to-fibre flat correction to a science RSS file.

    Divides the sky-subtracted plane and ERROR by ``C_i(λ) / THRUPUT`` for each fibre,
    producing a new RSS file with ``_FF.fits`` suffix. THRUPUT is the throughput the RSS
    rows were already divided by, so the fibre throughput is applied once.

    It also measures how flat the sky is within each benchside, as an independent check
    of the flat. Per fibre, the sky level is the median over the central 80% of its
    wavelength range; the benchside value is the robust scatter (1.4826 x MAD) of those
    levels, in %. Objects in a few fibres do not move a MAD. These go to the primary
    header as ``FFSB<bs>`` (raw, no throughput correction), ``FFST<bs>`` (the RSS
    throughput only), ``FFSA<bs>`` (after the flat) and ``FFSN<bs>`` (the median noise on
    one fibre's level, %, which says whether the frame can resolve the residual), with
    ``FFNSKIP`` for fibres left uncorrected.

    Parameters
    ----------
    rss_file : str
        Path to input science RSS FITS file.
    corrections_file : str
        Path to ``fibre_flat_corrections.fits``.
    output_file : str, optional
        Output path.  Defaults to replacing ``.fits`` with ``_FF.fits``.
    stats : dict, optional
        When given, receives ``'skipped'``: the ``(channel, benchside, fibre_id)``
        of each fibre left uncorrected (flagged MASK_NOT_FLAT_FIELDED).

    Returns
    -------
    output_file : str
        Path to the corrected RSS file.
    """
    if output_file is None:
        base, ext = os.path.splitext(rss_file)
        output_file = f"{base}_FF{ext}"

    logger.info(f"Applying fibre flat: {os.path.basename(rss_file)} → "
                f"{os.path.basename(output_file)}")

    # Load corrections indexed by (ext_name) → {fiber_id → row_index}
    corr_lookup = {}  # ext_name → {'fiber_ids', 'correction', 'wave', 'flags', 'correction_var'}
    with fits.open(corrections_file) as corr_hdul:
        corr_method = corr_hdul[0].header.get('METHOD', 'unknown')
        corr_wshape = str(corr_hdul[0].header.get('WSHAPE', 'lamp'))
        sflat_cards = {k: (corr_hdul[0].header[k], corr_hdul[0].header.comments[k])
                       for k in SFLAT_CARDS if k in corr_hdul[0].header}
        if corr_hdul[0].header.get('FIBIDS') != 'physical':
            raise CalibrationRecipeError(
                f"{os.path.basename(corrections_file)} labels fibres by extraction row, not "
                f"physical fibre id, so it would put the wrong flat on fibres above a dead "
                f"fibre. Rebuild it (re-run with clobber = true).")
        check_recipe(corr_hdul[0].header,
                     'lamp_flat' if corr_method == 'lamp_only' else 'twilight',
                     what=os.path.basename(corrections_file))
        for ext in corr_hdul[1:]:
            if ext.header.get('EXTNAME', '').endswith('_REF'):
                continue  # Skip reference spectrum extensions
            ext_name = ext.header['EXTNAME']
            col_names = ext.data.names if ext.data is not None else []
            entry = {
                'fiber_ids': ext.data['FIBER_ID'].copy(),
                'correction': ext.data['CORRECTION'].copy(),
                'wave': ext.data['WAVE'].copy(),
                'flags': (ext.data['FLAGS'].copy()
                          if 'FLAGS' in col_names else None),
                'correction_var': (ext.data['CORRECTION_VAR'].copy()
                                   if 'CORRECTION_VAR' in col_names else None),
            }
            corr_lookup[ext_name] = entry

    with fits.open(rss_file) as hdul:
        from llamas_pyjamas.File.llamasRSS import skysub_extname
        if bool(hdul[0].header.get('FIBRFLAT', False)):
            # e.g. a consolidated {exposure}_RSS_{channel}.fits picked up on a resumed run:
            # flat-fielding it again would divide by C_i twice.
            raise RSSStageError(f'{os.path.basename(rss_file)} is already fibre-flat-fielded '
                                f'(FIBRFLAT=True); refusing to apply the fibre flat again')
        sky_plane = skysub_extname(hdul)      # 'SKYSUB' (or 'FLUX' pre-rename)
        channel = hdul[0].header.get('CHANNEL', 'unknown').lower()

        flux = hdul[sky_plane].data.copy()
        error = hdul['ERROR'].data.copy()
        fibermap = hdul['FIBERMAP'].data
        # SKY gets the same division as the sky-subtracted plane, so the two share units:
        # with the base sky scaled by C_f(lambda) (Sky.skyThroughput) the flat-fielded SKY
        # is the camera's sky spectrum B, the reference the sky-subtracted plane is
        # measured against.
        sky_model = hdul['SKY'].data.astype(np.float64).copy() if 'SKY' in hdul else None

        # Read MASK for per-fibre flag injection
        try:
            mask_data = hdul['MASK'].data.copy().astype(np.int16)
        except KeyError:
            mask_data = np.zeros(flux.shape, dtype=np.int16)

        # Read WAVE for grid-mismatch fallback
        wave_data = hdul['WAVE'].data
        # Sky levels for the flatness check come from COUNTS (not sky-subtracted),
        # on pixels the extraction marked good.
        counts = hdul['COUNTS'].data if 'COUNTS' in hdul else None
        good_pix = mask_data == 0
        sky_levels = defaultdict(list)    # benchside -> [(before, after, noise)]
        skipped = []

        benchsides = np.array([
            bs.decode().strip() if isinstance(bs, bytes)
            else str(bs).strip()
            for bs in fibermap['BENCHSIDE']
        ])
        fiber_ids = fibermap['FIBER_ID']
        # The RSS planes were already divided by each fibre's throughput (THRUPUT), and
        # C_i holds the same throughput (T_i) times its wavelength shape, so the flat
        # divides by C_i / THRUPUT: the throughput is applied once.
        if 'THRUPUT' not in fibermap.names:
            raise RSSStageError(
                f'{os.path.basename(rss_file)} does not record the throughput its rows were '
                f'divided by (FIBERMAP THRUPUT), so the fibre flat would divide it out a second '
                f'time. It predates 2026-11-14: re-run with clobber = true.')
        row_tp = np.asarray(fibermap['THRUPUT'], dtype=float)

        n_applied = 0
        n_skipped = 0

        for row_idx in range(flux.shape[0]):
            bs = benchsides[row_idx]
            fid = int(fiber_ids[row_idx])

            # Parse benchside "1A" → bench='1', side='A'
            bench = bs[:-1]
            side_ch = bs[-1]
            ext_name = f"{channel}_{bench}_{side_ch}"

            if ext_name not in corr_lookup:
                logger.debug(f"Row {row_idx}: no corrections for {ext_name}")
                mask_data[row_idx, :] |= MASK_NOT_FLAT_FIELDED
                n_skipped += 1
                skipped.append((channel, bs, fid))
                continue

            corr_data = corr_lookup[ext_name]
            fid_arr = corr_data['fiber_ids']

            # Find the row in corrections matching this FIBER_ID
            match_mask = fid_arr == fid
            if not np.any(match_mask):
                logger.debug(f"Row {row_idx}: FIBER_ID {fid} not in "
                             f"corrections for {ext_name}")
                mask_data[row_idx, :] |= MASK_NOT_FLAT_FIELDED
                n_skipped += 1
                skipped.append((channel, bs, fid))
                continue

            match_idx = np.where(match_mask)[0][0]
            c_i = corr_data['correction'][match_idx]

            # Check if wavelength grids match (same arc solution → should match)
            if len(c_i) != flux.shape[1]:
                # Fallback: interpolate correction onto science grid.
                # Clamp to boundary values rather than 1.0 to avoid flux spikes
                # at dichroic edges where throughput may be far from unity.
                c_wave = corr_data['wave'][match_idx]
                sci_wave = wave_data[row_idx]
                finite_mask = np.isfinite(c_wave)
                left_val  = float(c_i[finite_mask][ 0]) if np.any(finite_mask) else 1.0
                right_val = float(c_i[finite_mask][-1]) if np.any(finite_mask) else 1.0
                c_i = np.interp(sci_wave, c_wave, c_i, left=left_val, right=right_val)
                logger.debug(
                    f"Row {row_idx} ({ext_name} fid={fid}): wavelength grid mismatch, "
                    f"extrapolated with boundary values ({left_val:.4f}, {right_val:.4f})"
                )

            # Apply correction: divide flux by C_i / tp; propagate flat variance into error
            tp = row_tp[row_idx] if np.isfinite(row_tp[row_idx]) and row_tp[row_idx] > 0 else 1.0
            c_i = np.asarray(c_i, dtype=float) / tp
            safe_c = np.where(np.isfinite(c_i) & (c_i > 0), c_i, 1.0)
            if counts is not None:
                level = _band_sky_level(counts[row_idx], error[row_idx],
                                        wave_data[row_idx], good_pix[row_idx], safe_c, tp)
                if level is not None:
                    sky_levels[bs].append(level)
            flux[row_idx] /= safe_c
            if sky_model is not None:
                sky_model[row_idx] /= safe_c

            var_c_arr = corr_data.get('correction_var')
            if var_c_arr is not None:
                var_c_row = var_c_arr[match_idx] / tp ** 2
                if len(var_c_row) != len(safe_c):
                    # Resample variance onto the (possibly interpolated) science grid
                    var_c_row = np.interp(wave_data[row_idx],
                                          corr_data['wave'][match_idx],
                                          var_c_row, left=0.0, right=0.0)
                sigma_c = np.sqrt(np.where(np.isfinite(var_c_row)
                                           & (var_c_row > 0),
                                           var_c_row, 0.0))
                error[row_idx] = np.sqrt(
                    (error[row_idx] / safe_c) ** 2
                    + (flux[row_idx] * sigma_c / safe_c ** 2) ** 2
                )
            else:
                error[row_idx] /= safe_c

            # OR per-fibre quality flags into the RSS mask
            flags_arr = corr_data.get('flags')
            if flags_arr is not None:
                fibre_flag = int(flags_arr[match_idx])
                if fibre_flag:
                    mask_data[row_idx, :] |= np.int16(fibre_flag)

            n_applied += 1

        logger.info(f"Applied fibre flat to {n_applied}/{flux.shape[0]} fibres "
                    f"({n_skipped} skipped)")
        if n_skipped:
            # Their flux stays on the un-flattened scale, so they are flagged bad, not
            # silently mixed in with the corrected fibres. assess_fibre_flat reports
            # them once for the whole run.
            logger.info(f"{os.path.basename(rss_file)}: {n_skipped} fibre(s) had no fibre-flat "
                        f"correction; flagged MASK_NOT_FLAT_FIELDED")
        if stats is not None:
            stats.setdefault('skipped', []).extend(skipped)

        # Write output RSS with corrected flux/error
        out_hdul = fits.HDUList()

        # Copy primary with extra keywords
        primary = hdul[0].copy()
        primary.header['FIBRFLAT'] = (True, 'Fibre-to-fibre flat applied')
        primary.header['FFLATFIL'] = (os.path.basename(corrections_file),
                                      'Fibre flat corrections file')
        primary.header['FFMETHD'] = (corr_method, 'Fibre flat method')
        primary.header['RSSSTAGE'] = ('ff', 'RSS processing stage (see rss_stage)')
        primary.header['FFVER'] = (FFVER, 'Fibre-flat version (4: night-sky superflat)')
        primary.header['FFWSHAPE'] = (corr_wshape, 'fibre colour shape W_i source')
        for key in SFLAT_CARDS:
            primary.header.remove(key, ignore_missing=True)
        for key, card in sflat_cards.items():
            primary.header[key] = card
        primary.header['HISTORY'] = (f'Fibre flat applied: {n_applied} fibres '
                                     f'corrected ({corr_method})')
        primary.header['FFNSKIP'] = (n_skipped, 'fibres without a fibre-flat correction')
        for bs in BENCHSIDES:
            for key in (f'FFSB{bs}', f'FFST{bs}', f'FFSA{bs}', f'FFSN{bs}'):
                primary.header.remove(key, ignore_missing=True)
            rows = np.array(sky_levels.get(bs, []), dtype=float).reshape(-1, 4)
            raw, tp_only, after = (_robust_scatter_pct(rows[:, j]) for j in range(3))
            noise = float(np.nanmedian(rows[:, 3])) * 100 if len(rows) else np.nan
            if not np.all(np.isfinite([raw, tp_only, after, noise])):
                continue
            primary.header[f'FFSB{bs}'] = (round(raw, 3), f'{bs} sky scatter, raw (no throughput), %')
            primary.header[f'FFST{bs}'] = (round(tp_only, 3), f'{bs} sky scatter, RSS throughput only, %')
            primary.header[f'FFSA{bs}'] = (round(after, 3), f'{bs} sky scatter after fibre flat, %')
            primary.header[f'FFSN{bs}'] = (round(noise, 3), f'{bs} noise on one fibre sky level, %')
        out_hdul.append(primary)

        # sky-subtracted plane — corrected (EXTNAME carried through the copied header)
        flux_hdu = fits.ImageHDU(flux, header=hdul[sky_plane].header.copy())
        flux_hdu.header['HISTORY'] = 'Fibre-to-fibre flat applied'
        out_hdul.append(flux_hdu)

        # ERROR — corrected
        error_hdu = fits.ImageHDU(error, header=hdul['ERROR'].header.copy())
        error_hdu.header['HISTORY'] = 'Fibre-to-fibre flat applied'
        out_hdul.append(error_hdu)

        # MASK — write updated mask (flags ORed in above)
        try:
            mask_hdu = fits.ImageHDU(mask_data, header=hdul['MASK'].header.copy())
        except KeyError:
            mask_hdu = fits.ImageHDU(mask_data)
        mask_hdu.header['EXTNAME'] = 'MASK'
        mask_hdu.header['HISTORY'] = 'Fibre flat quality flags ORed in'
        out_hdul.append(mask_hdu)

        # Copy remaining extensions (COUNTS, SKY, WAVE, FWHM, FIBERMAP). COUNTS is NOT
        # fibre-flat corrected: the sky framework uses it for the white-light source mask.
        # SKY is divided like the sky-subtracted plane (above), so both are in flat-fielded
        # units; the framework uses SKY as the OH line-shape template.
        for ext_name_copy in ['COUNTS', 'SKY', 'WAVE', 'FWHM', 'FIBERMAP']:
            try:
                hdu = hdul[ext_name_copy].copy()
            except KeyError:
                continue
            if ext_name_copy == 'SKY' and sky_model is not None:
                hdu.data = sky_model.astype(hdul['SKY'].data.dtype)
                hdu.header['SKYFLAT'] = (True, 'SKY divided by the fibre flat like SKYSUB')
                hdu.header['HISTORY'] = 'Fibre-to-fibre flat applied'
            out_hdul.append(hdu)

        # FIBERWCS (per-fibre positions + astrometry provenance) carries forward so the FF
        # stages keep it; it is keyed row-for-row to FIBERMAP, so check that before copying.
        # NOFLAT is deliberately dropped: a diagnostic plane that is neither flat- nor
        # pedestal-corrected.
        if 'FIBERWCS' in hdul:
            fw = hdul['FIBERWCS'].data
            same_rows = (len(fw) == len(fibermap)
                         and np.array_equal(np.asarray(fw['FIBER_ID']), np.asarray(fiber_ids))
                         and np.array_equal(np.char.strip(np.asarray(fw['BENCHSIDE']).astype(str)),
                                            benchsides))
            if not same_rows:
                raise RSSStageError(f'{os.path.basename(rss_file)}: FIBERWCS rows do not match '
                                    f'FIBERMAP (FIBER_ID/BENCHSIDE); not carrying it forward')
            out_hdul.append(hdul['FIBERWCS'].copy())

        out_hdul.writeto(output_file, overwrite=True)
        logger.info(f"FF RSS written: {output_file}")

    return output_file


def _cam_list(items, limit=6):
    items = list(items)
    text = ', '.join(items[:limit])
    return text + (f", … (+{len(items) - limit})" if len(items) > limit else '')


def assess_fibre_flat(corrections_file, ff_files, skipped=None):
    """Summarise a fibre flat for the terminal: a table plus layered warnings.

    Reads only the header cards written by the compute functions (``TI*``) and by
    :func:`apply_fibre_flat_to_rss` (``FFS*``, ``FFNSKIP``), so it works on resumed
    runs too.

    The table is the sky scatter left within each benchside after the flat
    (median over the frames able to measure it). The warnings, from categorical
    to per-fibre:

    * benchsides on lamp-only throughput, fibres on the benchside-median fallback
      T_i, and fibres left without a correction;
    * a benchside whose T_i scatter exceeds ``TI_RELATIVE_OUTLIER`` x the median
      of the other benchsides of its colour;
    * benchsides whose sky scatter after the flat exceeds the provisional
      ``FF_RESIDUAL_CEILING_PCT``, saying so plainly when that is all of them;
    * fibres more than ``TI_OUTLIER_SIGMA`` robust sigma from their benchside T_i.

    Parameters
    ----------
    corrections_file : str
        ``fibre_flat_corrections.fits``.
    ff_files : list of str
        The ``_FF`` RSS files the flat was applied to.
    skipped : iterable of (channel, benchside, fibre_id), optional
        Fibres left uncorrected (from ``apply_fibre_flat_to_rss(..., stats=)``),
        named individually when given.

    Returns
    -------
    lines : list of str
        The table, for the terminal and the log.
    warnings : list of str
        One line per check that fired.
    report_text : str
        One line for the end-of-run report.
    """
    ti = {}
    lamp_only = []
    with fits.open(corrections_file) as hdul:
        method = str(hdul[0].header.get('METHOD', 'unknown'))
        sflat = {k: hdul[0].header[k] for k in SFLAT_CARDS if k in hdul[0].header}
        for ext in hdul[1:]:
            name = ext.header.get('EXTNAME', '')
            if name.endswith('_REF') or 'CHANNEL' not in ext.header:
                continue
            key = (str(ext.header['CHANNEL']).strip().lower(),
                   f"{str(ext.header.get('BENCH', '')).strip()}{str(ext.header.get('SIDE', '')).strip()}")
            ti[key] = ext.header
            if method == 'lamp_only' or ext.header.get('METHOD') == 'lamp_only':
                lamp_only.append(key)

    after, before, tp_only = defaultdict(list), defaultdict(list), defaultdict(list)
    faint = set()
    n_skip_per_file = []
    for path in ff_files:
        try:
            hdr = fits.getheader(path)
        except OSError:
            continue
        ch = str(hdr.get('CHANNEL', '')).strip().lower()
        n_skip_per_file.append(int(hdr.get('FFNSKIP', 0) or 0))
        for bs in BENCHSIDES:
            a, b, n = hdr.get(f'FFSA{bs}'), hdr.get(f'FFSB{bs}'), hdr.get(f'FFSN{bs}')
            if a is None:
                continue
            if n is not None and n < FF_RESIDUAL_MAX_NOISE_PCT:
                after[(ch, bs)].append(a)
                before[(ch, bs)].append(b)
                # FFST (RSS throughput only) exists from FFVER 2; before that FFSB was it.
                tp_only[(ch, bs)].append(hdr.get(f'FFST{bs}', b))
            else:
                faint.add((ch, bs))

    colours = [c for c in ('red', 'green', 'blue')
               if any(k[0] == c for k in list(ti) + list(after) + list(faint))]
    resid = {k: float(np.median(v)) for k, v in after.items()}
    resid_before = {k: float(np.median(v)) for k, v in before.items()}
    resid_tp = {k: float(np.median(v)) for k, v in tp_only.items()}

    def cam(key):
        return f"{key[0]} {key[1]}"

    # ── Table ──
    label = 'lamp only' if method == 'lamp_only' else method
    def span(values, ch):
        v = [values[(ch, bs)] for bs in BENCHSIDES if (ch, bs) in values]
        return f"{min(v):.1f}–{max(v):.1f}" if v else '—'

    lines = [f"Fibre flat ({label}): sky scatter within each benchside after the flat, %",
             f"{'':7}" + ''.join(f"{bs:>6}" for bs in BENCHSIDES) + f"   {'raw':<10}tp only"]
    for ch in colours:
        cells = ''.join(f"{resid[(ch, bs)]:6.1f}" if (ch, bs) in resid else f"{'—':>6}"
                        for bs in BENCHSIDES)
        lines.append(f"{ch:<7}{cells}   {span(resid_before, ch):<10}{span(resid_tp, ch)}")
    narrow = {k: h['WINRMS'] for k, h in ti.items() if 'WINRMS' in h}
    if narrow:
        n_dips = sum(int(h.get('WINDIP', 0) or 0) for h in ti.values())
        lines.append(f"Lamp shape W_i: narrow rms {min(narrow.values()):.2f}–"
                     f"{max(narrow.values()):.2f}% (provisional ceiling "
                     f"{NARROW_CEILING_PCT:g}%), {n_dips} dips deeper than {NARROW_DIP_PCT:g}%")
    tested = {k: (int(h['WIDIPN']), float(h.get('WIDIPTW', 0.0))) for k, h in ti.items()
              if int(h.get('WIDIPN', 0) or 0) > 0}
    if tested:
        n_t = sum(n for n, _ in tested.values())
        n_m = sum(round(n * f) for n, f in tested.values())
        lines.append(f"Twilight check: {n_m}/{n_t} W_i dips deeper than {TWILIGHT_DIP_PCT:g}% "
                     f"are not in the twilight")
    if faint - set(resid):
        lines.append(f"— : sky too faint to measure (noise on a fibre's level ≥ "
                     f"{FF_RESIDUAL_MAX_NOISE_PCT:.1f}%)")
    sflat_source = str(sflat.get('SFLAT', '')).strip()
    if sflat_source == 'run':
        steps = {c: [float(h['SFBENCH']) for k, h in ti.items() if k[0] == c and 'SFBENCH' in h]
                 for c in colours}
        rms = {c: [float(h['SFRMS']) for k, h in ti.items() if k[0] == c and 'SFRMS' in h]
               for c in colours}
        lines.append(f"Night-sky superflat from {sflat.get('SFLATN')} frames in "
                     f"{sflat.get('SFLATNF')} fields: bench-side levels "
                     + ', '.join(f"{c} {min(v):.3f}–{max(v):.3f}" for c, v in steps.items() if v)
                     + "; within-bench scatter "
                     + ', '.join(f"{c} ≤{max(v):.1f}%" for c, v in rms.items() if v))
    elif sflat_source == 'none':
        lines.append(f"Night-sky superflat: none (twilight levels only): "
                     f"{sflat.get('SFLATWHY', '')}")

    # ── Checks ──
    warnings = []
    if sflat_source == 'none' and str(sflat.get('SFLATWHY', '')) != 'superflat = off':
        warnings.append(f"No night-sky superflat ({sflat.get('SFLATWHY', 'no reason recorded')}):"
                        f" fibre levels from the twilight alone, bench-side steps of a few % remain")
    if lamp_only:
        if method == 'lamp_only' or len(lamp_only) == len(ti):
            warnings.append("Lamp-only fibre flat (no twilight): the lamp's illumination "
                            "pattern is left in the science data")
        else:
            warnings.append(f"Lamp-only throughput (no twilight data) for "
                            f"{_cam_list(cam(k) for k in sorted(lamp_only))}")

    fallback = {k: int(h.get('TINFALL', 0) or 0) for k, h in ti.items()}
    fallback = {k: n for k, n in fallback.items() if n}
    if fallback:
        warnings.append(f"{sum(fallback.values())} fibre(s) use the benchside-median T_i "
                        f"(no usable twilight): "
                        f"{_cam_list(f'{cam(k)} {n}' for k, n in sorted(fallback.items()))}")

    unflat = sorted(set(skipped or ()))
    if unflat:
        warnings.append(f"{len(unflat)} fibre(s) not flat-fielded (MASK_NOT_FLAT_FIELDED): "
                        f"{_cam_list(f'{c} {bs} #{fid}' for c, bs, fid in unflat)}")
    elif any(n_skip_per_file):
        warnings.append(f"Up to {max(n_skip_per_file)} fibre(s) per RSS not flat-fielded "
                        f"(MASK_NOT_FLAT_FIELDED)")

    lamp_set = set(lamp_only)
    for ch in colours:
        scat = {k: h['TIMAD'] for k, h in ti.items()
                if k[0] == ch and 'TIMAD' in h and k not in lamp_set}
        for k, v in sorted(scat.items()):
            others = [o for kk, o in scat.items() if kk != k]
            if len(others) >= 3 and v > TI_RELATIVE_OUTLIER * np.median(others):
                warnings.append(f"T_i scatter outlier: {cam(k)} {v:.1f}% "
                                f"(other {ch} benchsides' median {np.median(others):.1f}%)")

    over = sorted(k for k, v in resid.items() if v > FF_RESIDUAL_CEILING_PCT)
    worse = sorted(k for k in resid if resid[k] > resid_tp.get(k, np.inf))
    if worse:
        warnings.append(f"The fibre flat leaves more sky scatter than the RSS throughput alone "
                        f"on {len(worse)}/{len(resid)} benchsides: "
                        f"{_cam_list(f'{cam(k)} {resid_tp[k]:.1f}→{resid[k]:.1f}%' for k in worse)}")

    rough = sorted(k for k, v in narrow.items() if v > NARROW_CEILING_PCT)
    if rough:
        warnings.append(f"Narrow structure in the lamp shape W_i above {NARROW_CEILING_PCT:g}% "
                        f"(provisional) on {len(rough)}/{len(narrow)} benchsides: "
                        f"{_cam_list(f'{cam(k)} {narrow[k]:.2f}%' for k in rough)}")
    unseen = sorted(k for k, (n, f) in tested.items() if f > TWILIGHT_UNCONFIRMED_MAX)
    if unseen:
        warnings.append(f"W_i dips deeper than {TWILIGHT_DIP_PCT:g}% that the twilight does not "
                        f"show (more than {TWILIGHT_UNCONFIRMED_MAX:.0%}, provisional) on "
                        f"{_cam_list(f'{cam(k)} {tested[k][1]:.0%} of {tested[k][0]}' for k in unseen)}"
                        f": the lamp flat put them there, and each becomes a fake emission bump")
    if over:
        n = len(resid)
        msg = (f"Sky scatter after the flat exceeds the {FF_RESIDUAL_CEILING_PCT:g}% ceiling "
               f"(provisional) on {len(over)}/{n} benchsides")
        if len(over) < n:
            msg += f": {_cam_list(f'{cam(k)} {resid[k]:.1f}%' for k in over)}"
        if len(over) == n:
            msg += " — the fibre flat is not flattening the sky"
        warnings.append(msg)

    outliers = {k: int(h.get('TINOUT', 0) or 0) for k, h in ti.items()}
    outliers = {k: n for k, n in outliers.items() if n}
    if outliers:
        warnings.append(f"{sum(outliers.values())} fibre(s) with T_i > {TI_OUTLIER_SIGMA:g} "
                        f"robust sigma from their benchside median: "
                        f"{_cam_list(f'{cam(k)} {n}' for k, n in sorted(outliers.items()))}")

    # ── One line for the end-of-run report ──
    if resid:
        report = (f"{label} · sky scatter after flat {min(resid.values()):.1f}–"
                  f"{max(resid.values()):.1f}%")
        if resid_tp:
            report += (f" (throughput only {min(resid_tp.values()):.1f}–"
                       f"{max(resid_tp.values()):.1f}%)")
        if narrow:
            report += f" · W_i narrow rms ≤ {max(narrow.values()):.2f}%"
        if over:
            report += f" · over {FF_RESIDUAL_CEILING_PCT:g}% on {len(over)}/{len(resid)} ⚠️"
    else:
        report = f"{label} · sky too faint to measure the residual"
    if sflat_source == 'run':
        report += f" · superflat {sflat.get('SFLATN')} frames/{sflat.get('SFLATNF')} fields"
    elif sflat_source == 'none':
        report += " · no superflat" + (" ⚠️" if str(sflat.get('SFLATWHY', '')) != 'superflat = off'
                                       else " (off)")
    if unflat or any(n_skip_per_file):
        report += f" · {len(unflat) or max(n_skip_per_file)} fibres not flat-fielded"
    return lines, warnings, report


# ──────────────────────────────────────────────────────────────────────────────
# Cross-bench diagnostics
# ──────────────────────────────────────────────────────────────────────────────

def _cross_bench_diagnostic(channel_refs):
    """Compare reference spectra across benchsides within each channel.

    Logs RMS deviation between each benchside's reference and the
    channel-wide median.  Warns if any benchside deviates by > 5%.

    Parameters
    ----------
    channel_refs : dict
        ``{channel: [(ext_name, common_wave, reference), ...]}``
    """
    for channel, ref_list in channel_refs.items():
        if len(ref_list) < 2:
            continue

        # Resample all references onto the widest common grid
        all_waves = [w for _, w, _ in ref_list if len(w) > 0]
        if not all_waves:
            continue
        w_min = min(w.min() for w in all_waves)
        w_max = max(w.max() for w in all_waves)
        n_pts = max(len(w) for w in all_waves)
        grid = np.linspace(w_min, w_max, n_pts)

        resampled = []
        names = []
        for name, w, r in ref_list:
            if len(w) == 0 or len(r) == 0:
                continue
            rs = np.interp(grid, w, r, left=np.nan, right=np.nan)
            resampled.append(rs)
            names.append(name)

        if len(resampled) < 2:
            continue

        stack = np.array(resampled)
        channel_median = np.nanmedian(stack, axis=0)

        logger.info(f"Cross-bench diagnostic for {channel} channel "
                    f"({len(names)} benchsides):")
        for i, name in enumerate(names):
            valid = np.isfinite(stack[i]) & np.isfinite(channel_median) \
                    & (channel_median > MIN_REF_FLUX)
            if np.sum(valid) == 0:
                continue
            ratio = stack[i, valid] / channel_median[valid]
            med_ratio = np.median(ratio)
            rms  = np.sqrt(np.mean((ratio - med_ratio) ** 2)) * 100  # RMS around bench median
            bias = (med_ratio - 1.0) * 100                           # offset from channel level
            flag = " *** CHECK ***" if rms > 5.0 or abs(bias) > 10.0 else ""
            logger.info(f"  {name}: median offset={bias:+.2f}%  "
                        f"RMS={rms:.2f}%{flag}")
