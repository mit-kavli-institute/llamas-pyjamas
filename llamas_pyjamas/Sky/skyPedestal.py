"""
llamas_pyjamas.Sky.skyPedestal
==============================
Per-camera additive continuum pedestal (experimental).

The base B-spline sky model (``skyModel_1d``) captures the OH lines but leaves a small positive
additive continuum floor in each camera (see ``Sky/diagnosis/DIAGNOSIS.md``). That floor is
coherent per camera, so rotated dithers cross-hatch it into stacked-image striping, and in blue
the large flux calibration amplifies it.

This module estimates the floor from **known-blank fibres** and adds it to the sky model so it is
subtracted in the **counts domain, BEFORE flux calibration**. ``skyModel_1d`` is untouched, and
the step is **config-gated, default OFF** (``sky_pedestal``).

Risk: it could subtract real diffuse emission. Two guards:
1. it is a **continuum** term (median-filtered), so narrow line emission is preserved;
2. it is measured only from **conservatively-selected blank fibres** (the faintest per camera).

Public API
----------
estimate_pedestal(counts, sky, blank_mask, *, cont_window, clip_negative) -> pedestal[nwave]
apply_continuum_pedestal(science, config) -> list  (adds the pedestal to each camera's .sky in place)
"""

import logging
import numpy as np
from scipy.ndimage import median_filter

from llamas_pyjamas.Utils.maskedSums import row_total

logger = logging.getLogger(__name__)

# Defaults (overridable via the pipeline config).
PEDESTAL_WINDOW = 51        # continuum median-filter width (pixels); >> OH/line widths
PEDESTAL_NFIBRES = 40       # scope='camera': the N faintest fibres per camera
SLIT_WINDOW = 15            # scope='slit': running-median half-width along the slit (fibres)
EDGE_WINDOW = 4             # edge-refine: running-median half-width (fibres); small enough to
                           # follow the ~7-fibre slit-edge ramp
DEFAULT_SCOPE = 'template'  # floor template x one amplitude per frame, then the per-fibre offset.
                           # In single frames the template adds little once the master dark is
                           # subtracted, but what it removes is the same in every frame of a run
                           # and does not average down: stacks of ut20260930_01 have ~1.5x the
                           # background scatter without it (no change on ut20261001_02).
                           # 'edge' (per-fibre offset alone) / 'slit' / 'camera' remain as options.
EDGE_SCOPES = ('edge', 'template')   # scopes that apply the edge refine
BLANK_PCT = 60.0            # scope='slit'/edge-refine: blank = faintest this-percent of live fibres
MIN_BLANK = 5               # need at least this many blank fibres to estimate a pedestal


def estimate_pedestal(counts, sky, blank_mask, *, cont_window=PEDESTAL_WINDOW,
                      clip_negative=False):
    """Per-camera additive continuum pedestal from blank fibres.

    Parameters
    ----------
    counts, sky : array_like (n_fiber, n_wave)
        The camera's extracted counts and the base sky model already applied
        (per fibre ``sky = spline(xshift) * throughput``).
    blank_mask : array_like[bool] (n_fiber,)
        Fibres to measure the floor from (known blank — the faintest, so they
        carry sky + instrumental floor but no object).
    cont_window : int
        Median-filter width (pixels) that removes residual OH and any narrow
        line emission, leaving a smooth continuum, so line emission is preserved.
    clip_negative : bool
        If True, clip the pedestal at 0 (the floor is positive; negative edge
        over-subtraction is handled separately).

    Returns
    -------
    np.ndarray (n_wave,)
        The additive continuum to ADD to the sky model (subtracted from the data).
    """
    counts = np.asarray(counts, float)
    sky = np.asarray(sky, float)
    resid = counts - sky                                   # residual after the base sky model
    idx = np.where(np.asarray(blank_mask, bool))[0]
    nwave = resid.shape[1]
    if idx.size < MIN_BLANK:
        logger.warning("skyPedestal: only %d blank fibres (<%d); pedestal=0", idx.size, MIN_BLANK)
        return np.zeros(nwave)
    win = max(3, int(cont_window) | 1)                     # odd window
    cont = np.empty((idx.size, nwave))
    for k, i in enumerate(idx):
        cont[k] = median_filter(np.nan_to_num(resid[i], nan=0.0), size=win, mode="nearest")
    ped = np.nanmedian(cont, axis=0)                       # robust across blank fibres
    ped = np.nan_to_num(ped, nan=0.0)
    if clip_negative:
        ped = np.clip(ped, 0.0, None)
    return ped


def estimate_slit_pedestal(counts, sky, blank_mask, *, cont_window=PEDESTAL_WINDOW,
                           slit_window=SLIT_WINDOW, clip_negative=False):
    """Per-fibre additive continuum pedestal, SMOOTH ALONG THE SLIT (scope='slit').

    The residual floor is a smooth, low-order profile along the slit, not a per-camera constant.
    Each *blank* fibre's continuum residual (median-filtered in wavelength, so narrow lines never
    enter) is fit, for EVERY fibre, with a LOCAL LINEAR profile over the blank fibres within
    ``slit_window``. Unlike a running median this is unbiased at the slit ends, and object fibres
    are interpolated from blank neighbours, so an object's own continuum never enters.

    Returns
    -------
    np.ndarray (n_fiber, n_wave)
        The additive continuum to ADD to each fibre's sky model.
    """
    counts = np.asarray(counts, float)
    sky = np.asarray(sky, float)
    resid = counts - sky
    nfib, nwave = resid.shape
    idx = np.where(np.asarray(blank_mask, bool))[0]
    if idx.size < MIN_BLANK:
        logger.warning("skyPedestal(slit): only %d blank fibres (<%d); pedestal=0",
                       idx.size, MIN_BLANK)
        return np.zeros((nfib, nwave))
    win = max(3, int(cont_window) | 1)
    cont = np.empty((idx.size, nwave))
    for k, i in enumerate(idx):
        cont[k] = median_filter(np.nan_to_num(resid[i], nan=0.0), size=win, mode="nearest")
    W = max(3, int(slit_window))
    ped = np.empty((nfib, nwave))
    for i in range(nfib):
        d = idx - i
        sel = np.where(np.abs(d) <= W)[0]
        if sel.size < 4:                                    # sparse blanks: take the nearest few
            sel = np.argsort(np.abs(d))[:max(4, MIN_BLANK)]
        x = d[sel].astype(float)
        A = np.column_stack([np.ones_like(x), x])
        coef, *_ = np.linalg.lstsq(A, cont[sel], rcond=None)   # (2, n_wave)
        ped[i] = coef[0]                                    # local linear fit evaluated AT fibre i
    ped = np.nan_to_num(ped, nan=0.0)
    if clip_negative:
        ped = np.clip(ped, 0.0, None)
    return ped


def _clean_template(T):
    """Mask dead-fibre spikes in a template (rows whose level is a strong outlier vs the smooth
    along-slit profile) and replace them by along-slit interpolation."""
    prof = np.nanmedian(T, axis=1)
    sm = median_filter(np.nan_to_num(prof, nan=0.0), size=11, mode="nearest")
    dev = prof - sm
    mad = 1.4826 * np.nanmedian(np.abs(dev - np.nanmedian(dev)))
    bad = ~np.isfinite(prof) | (np.abs(dev) > 5 * max(mad, 1e-3))
    if bad.any() and (~bad).sum() > 5:
        idx = np.arange(T.shape[0])
        for k in range(T.shape[1]):
            col = T[:, k]
            good = ~bad & np.isfinite(col)
            if good.sum() > 5:
                T[bad, k] = np.interp(idx[bad], idx[good], col[good])
    return T


def resolve_template_path(config, channel):
    """Resolve the floor-template path for ``channel`` with graceful fallback (no hard crash):
    config ``sky_pedestal_template`` ({channel}-substituted) if present, else the shipped package
    template ``llamas_pyjamas/calib/floor_template_cps_{channel}.fits``. Returns a path or None."""
    import os
    path = config.get("sky_pedestal_template")
    if path:
        path = str(path).replace("{channel}", str(channel))
        if os.path.exists(path):
            return path
        logger.warning("skyPedestal: sky_pedestal_template %s not found; trying shipped fallback", path)
    import llamas_pyjamas
    shipped = os.path.join(os.path.dirname(llamas_pyjamas.__file__), 'calib',
                           f'floor_template_cps_{channel}.fits')
    if os.path.exists(shipped):
        logger.info("skyPedestal: using shipped fallback template %s", shipped)
        return shipped
    logger.warning("skyPedestal: no floor template for channel %s (config or shipped); pedestal skipped",
                   channel)
    return None


def load_template_for(config, channel):
    """Load the per-camera floor templates for ``channel``. Returns ``(templates, bunit)`` where
    templates maps cam -> cleaned (nfib, NLBIN) and bunit is 'counts/s' (scale by exptime on apply)
    or 'counts' (legacy). Uses :func:`resolve_template_path` (graceful fallback)."""
    from llamas_pyjamas.Sky.skyFloorTemplate import load_template, read_template_bunit
    path = resolve_template_path(config, channel)
    if not path:
        return {}, 'counts'
    tpl = load_template(path, channel=channel)
    return {cam: _clean_template(T) for cam, T in tpl.items()}, read_template_bunit(path)


def estimate_template_pedestal(counts, sky, blank_mask, T, *, cont_window=PEDESTAL_WINDOW,
                               amp_range=(0.0, 3.0)):
    """Template-scope pedestal: static shape ``T`` (nfib, nbin) x ONE amplitude fitted on this
    frame's blank fibres (robust: one positive-outlier clip rejects residual object light).

    Returns ``(ped_full (nfib, nwave), amplitude)``; amplitude clamped to ``amp_range``
    (negative scattered light is unphysical)."""
    counts = np.asarray(counts, float)
    sky = np.asarray(sky, float)
    nfib, nwave = counts.shape
    nbin = T.shape[1]
    edges = np.linspace(0, nwave, nbin + 1).astype(int)
    win = max(3, int(cont_window) | 1)
    idxb = np.where(np.asarray(blank_mask, bool))[0]
    cont = np.full((idxb.size, nbin), np.nan)
    for k, i in enumerate(idxb):
        sm = median_filter(np.nan_to_num(counts[i] - sky[i], nan=0.0), size=win, mode="nearest")
        for b in range(nbin):
            seg = sm[edges[b]:edges[b + 1]]
            if seg.size > 5:
                cont[k, b] = np.median(seg)
    tt = T[idxb]
    m = np.isfinite(cont) & np.isfinite(tt)
    if m.sum() < 100 or np.nansum(tt[m] ** 2) <= 0:
        logger.warning("skyPedestal(template): too little data to fit amplitude; a=1")
        a = 1.0
    else:
        a = float(np.nansum(cont[m] * tt[m]) / np.nansum(tt[m] ** 2))
        resid = cont - a * tt
        s = 1.4826 * np.nanmedian(np.abs(resid[m] - np.nanmedian(resid[m])))
        keep = m & (resid < np.nanmedian(resid[m]) + 3 * max(s, 1e-3))   # clip positive outliers
        if keep.sum() > 100:
            a = float(np.nansum(cont[keep] * tt[keep]) / np.nansum(tt[keep] ** 2))
    a = float(np.clip(a, *amp_range))
    # upsample the binned template to the full wavelength grid
    centers = 0.5 * (edges[:-1] + edges[1:])
    ped = np.empty((nfib, nwave))
    xg = np.arange(nwave)
    for i in range(nfib):
        row = T[i]
        g = np.isfinite(row)
        ped[i] = np.interp(xg, centers[g], row[g]) if g.sum() > 2 else 0.0
    return a * ped, a


def _blank_mask_frac(sci, pct):
    """Blank fibres as the faintest ``pct`` percent of live fibres — spans the whole slit
    (needed for the along-slit running median), unlike a fixed dimmest-N which can cluster."""
    from llamas_pyjamas.Sky.skySelect import build_sky_mask
    counts = np.asarray(sci.counts, float)
    tp = getattr(sci, "relative_throughput", None)
    if tp is not None:
        tp = np.asarray(tp, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            bright = np.nan_to_num(row_total(np.where(tp[:, None] > 0, counts / tp[:, None], np.nan)))
    else:
        bright = np.nan_to_num(row_total(counts))
    finite = np.isfinite(bright) & (bright != 0)
    dead = getattr(sci, "dead_fibers", None) or []
    for d in dead:
        if 0 <= d < finite.size:
            finite[d] = False
    if not finite.any():
        return finite
    cut = np.nanpercentile(bright[finite], float(pct))
    mask = finite & (bright <= cut)
    return build_sky_mask(method="manual", explicit=mask).mask


def _blank_mask(sci, n_fibres):
    """Conservative blank-fibre mask for one camera: the ``n_fibres`` faintest live fibres.

    Uses throughput-corrected white-light as the brightness proxy (matching the base sky model), via
    the shared provider so 'blank' means the same thing everywhere."""
    from llamas_pyjamas.Sky.skySelect import build_sky_mask
    counts = np.asarray(sci.counts, float)
    tp = getattr(sci, "relative_throughput", None)
    if tp is not None:
        tp = np.asarray(tp, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            bright = np.nan_to_num(row_total(np.where(tp[:, None] > 0, counts / tp[:, None], np.nan)))
    else:
        bright = np.nan_to_num(row_total(counts))
    finite = np.isfinite(bright) & (bright != 0)
    dead = getattr(sci, "dead_fibers", None) or []
    for d in dead:
        if 0 <= d < finite.size:
            finite[d] = False
    return build_sky_mask(bright, finite, method="dimmest", n_fibres=int(n_fibres)).mask


def edge_refine_profile(counts, sky, blank_mask, window=EDGE_WINDOW, bad=None):
    """Residual per-slit-position continuum offset -> per-fibre additive correction.

    Removes the smooth per-fibre continuum residual the main sky subtraction leaves behind (worst as
    a ~7-fibre over-subtraction ramp at each benchside slit edge). Fibres map to
    contiguous bands in the reconstructed image, so this residual shows up as horizontal benchside
    STRIPING. Per benchside, per exposure:
      1. r[i] = median over the USABLE wavelengths of (counts-sky)[i] (blind to narrow spectral
         features). Pixels flagged in ``bad`` (n_fib, n_wave) and pixels with no counts (zero-filled
         or non-finite) are left out: a zero-filled pixel has a residual of -sky, or of exactly 0
         beyond the sky model, and either one moves the median (+0.8 ADU left in every blank fibre,
         and no correction at all in blue, on ut20261001_02).
      2. prof[i] = median of r over the BLANK fibres (``blank_mask``) within ``window`` positions
         of i -> a running median ALONG the slit; window small to follow the edge ramp.
    Returns prof (n_fib,), a WAVELENGTH-FLAT per-fibre offset to ADD to the sky model.

    Being a per-fibre DC shift taken from blank neighbours, it preserves line ratios / EWs /
    profiles, never subtracts a fibre's own flux, and does not absorb diffuse LINE emission.
    CAVEAT: a diffuse, spectrally-flat CONTINUUM filling a benchside's faint fibres is
    indistinguishable from a sky residual, so this assumes the IFU is >~60% blank sky. Disable it
    (``sky_pedestal_edge_refine = False``) when sky comes from dedicated blank-sky exposures.
    """
    counts = np.asarray(counts, float); sky = np.asarray(sky, float)
    nfib = counts.shape[0]
    idx = np.where(np.asarray(blank_mask, bool))[0]
    if idx.size < MIN_BLANK:
        return np.zeros(nfib)
    usable = np.isfinite(counts) & (counts != 0) & np.isfinite(sky)
    if bad is not None:
        usable &= ~np.asarray(bad, bool)
    r = np.full(nfib, np.nan)
    for i in idx:
        d = counts[i] - sky[i]
        fin = usable[i]
        if fin.sum() > 50:
            r[i] = np.nanmedian(d[fin])
    ok = idx[np.isfinite(r[idx])]
    if ok.size < MIN_BLANK:
        return np.zeros(nfib)
    W = max(1, int(window))
    prof = np.zeros(nfib)
    for i in range(nfib):
        near = ok[np.abs(ok - i) <= W]
        if near.size < 3:
            near = ok[np.argsort(np.abs(ok - i))[:max(3, MIN_BLANK)]]
        prof[i] = np.nanmedian(r[near])
    return np.nan_to_num(prof, nan=0.0)


def apply_continuum_pedestal(science, config, metadata=None, frame_exptime=None):
    """Add a per-camera additive continuum pedestal to each science camera's ``.sky`` (in place).

    ``science`` is the list of per-camera extraction objects from a sky-subtracted pkl (``.sky``
    already populated by ``skyModel_1d``). Config keys (all optional):

    * ``sky_pedestal_scope``    'template' (default: static floor template x one amplitude per
                                frame, then the per-fibre offset), 'edge' (the per-fibre offset
                                alone, see :func:`edge_refine_profile`), 'slit'
                                (per-fibre profile, smooth along the slit) or 'camera' (one constant
                                profile per camera; falsified for the striping, kept for comparison)
    * ``sky_pedestal_window``   continuum median-filter width in wavelength (px), default 51
    * ``sky_pedestal_slit_window``  scope='slit': running-median half-width along the slit (fibres), default 15
    * ``sky_pedestal_blank_pct``    scope='slit': blank = faintest this-% of live fibres, default 60
    * ``sky_pedestal_nfibres``  scope='camera': blank fibres per camera, default 40
    * ``sky_pedestal_clip_negative``  clip pedestal at 0, default False
    * ``sky_pedestal_edge_refine``  scope='edge'/'template': remove the residual per-fibre continuum
                                offset -> flattens benchside striping. Default True. ASSUMES the IFU
                                is >~60% blank sky; set False when sky is measured from dedicated
                                blank-sky exposures (source-filled fields).
    * ``sky_pedestal_edge_window``  edge-refine running-median half-width (fibres), default 4

    Returns ``science`` (mutated). Each camera also gets a ``.sky_pedestal`` attribute
    ((n_wave,) for 'camera', (n_fib, n_wave) for 'slit') for provenance/diagnostics.
    Placeholder/empty cameras are skipped.
    """
    win = int(config.get("sky_pedestal_window", PEDESTAL_WINDOW))
    nfib = int(config.get("sky_pedestal_nfibres", PEDESTAL_NFIBRES))
    clip = bool(config.get("sky_pedestal_clip_negative", False))
    scope = str(config.get("sky_pedestal_scope", DEFAULT_SCOPE)).lower()
    slit_win = int(config.get("sky_pedestal_slit_window", SLIT_WINDOW))
    blank_pct = float(config.get("sky_pedestal_blank_pct", BLANK_PCT))
    templates = {}                                         # channel -> {cam: T}, lazy-loaded
    template_bunit = {}                                     # channel -> 'counts/s' | 'counts'
    n_applied = 0
    for j, sci in enumerate(science):
        counts = getattr(sci, "counts", None)
        sky = getattr(sci, "sky", None)
        if counts is None or sky is None:
            continue
        counts = np.asarray(counts, float)
        if not np.any(np.isfinite(counts)) or np.nanmax(np.abs(np.nan_to_num(counts))) == 0:
            continue                                       # placeholder / missing camera
        if scope == "template":
            # static per-camera template shape x one per-frame amplitude (safest for fields with
            # diffuse emission filling the IFU: the shape comes from OTHER frames/fields)
            md = metadata[j] if metadata is not None and j < len(metadata) else {}
            chan = str(md.get("channel", getattr(sci, "channel", ""))).lower()
            cam = f"{md.get('bench', getattr(sci, 'bench', ''))}{md.get('side', getattr(sci, 'side', ''))}"
            if chan not in templates:
                try:
                    templates[chan], template_bunit[chan] = load_template_for(config, chan)
                except Exception as exc:                   # noqa: BLE001
                    logger.warning("skyPedestal(template): no template for channel %r (%s)",
                                   chan, exc)
                    templates[chan], template_bunit[chan] = {}, 'counts'
            T = templates[chan].get(cam)
            if T is None or T.shape[0] != counts.shape[0]:
                logger.warning("skyPedestal(template): no matching template for %s %s; skipped",
                               chan, cam)
                continue
            # counts/s templates: scale by this frame's exposure time so the fitted amplitude stays
            # ~O(1) and the [0,3] clamp remains meaningful (legacy 'counts' templates: no scaling).
            if template_bunit.get(chan) == 'counts/s' and frame_exptime and frame_exptime > 0:
                T = T * float(frame_exptime)
            blank = _blank_mask_frac(sci, blank_pct)
            ped, amp = estimate_template_pedestal(counts, np.asarray(sky, float), blank, T,
                                                  cont_window=win)
            sci.sky = np.asarray(sky, float) + ped
            sci.sky_pedestal_amp = amp
            logger.info("skyPedestal(template): %s %s amplitude=%.2f", chan, cam, amp)
        elif scope == "edge":
            ped = np.zeros_like(counts)                    # the per-fibre offset below is the correction
        elif scope == "slit":
            # smooth along-slit per-fibre profile (the diagnosed shape of the residual floor)
            blank = _blank_mask_frac(sci, blank_pct)
            ped = estimate_slit_pedestal(counts, np.asarray(sky, float), blank,
                                         cont_window=win, slit_window=slit_win,
                                         clip_negative=clip)
            sci.sky = np.asarray(sky, float) + ped         # (n_fib, n_wave)
        else:
            # scope='camera': one constant profile per camera (falsified for the striping;
            # kept for comparison/experimentation)
            blank = _blank_mask(sci, nfib)
            ped = estimate_pedestal(counts, np.asarray(sky, float), blank,
                                    cont_window=win, clip_negative=clip)
            sci.sky = np.asarray(sky, float) + ped[None, :]
        sci.sky_pedestal = ped
        # edge-refine: remove the residual per-fibre continuum offset (benchside striping). Assumes
        # >~60% blank sky. Not for 'slit', which is already per-fibre along the slit.
        if scope in EDGE_SCOPES and bool(config.get("sky_pedestal_edge_refine", True)):
            er = edge_refine_profile(counts, np.asarray(sci.sky, float),
                                     _blank_mask_frac(sci, blank_pct),
                                     window=int(config.get("sky_pedestal_edge_window", EDGE_WINDOW)))
            sci.sky = np.asarray(sci.sky, float) + er[:, None]
            sci.sky_edge_refine = er
        n_applied += 1
    logger.info("skyPedestal: applied continuum pedestal (scope=%s) on %d/%d cameras "
                "(wave window=%d px)", scope, n_applied, len(science), win)
    return science


def _short_exposure(hdr, config):
    """True if this frame is too short for a meaningful pedestal (standards etc.).

    Short exposures accumulate almost no sky, so the floor is negligible and the per-frame
    amplitude fit would be noise-dominated. Threshold: ``sky_pedestal_min_exptime`` (s, default
    300). An unknown exposure time (0/absent) is treated as long (proceed)."""
    min_expt = float(config.get("sky_pedestal_min_exptime", 300.0))
    if hdr is None:
        return False
    from llamas_pyjamas.Utils.utils import exposure_time
    expt = exposure_time(hdr, default=0.0)
    try:
        expt = float(expt or 0.0)
    except (TypeError, ValueError):
        return False
    return 0.0 < expt < min_expt


def apply_pedestal_file(sky1d_file, config):
    """Load a ``*_sky1d_extractions.pkl``, add the continuum pedestal, and save a new pkl.

    Thin pkl-I/O wrapper around :func:`apply_continuum_pedestal` for the pipeline. Returns the path
    to the written ``*_sky1dped_extractions.pkl`` (the RSS is then built from it). Leaves the input
    file untouched so the step is reversible."""
    from llamas_pyjamas.Extract.extractLlamas import ExtractLlamas, save_extractions
    d = ExtractLlamas.loadExtraction(sky1d_file)
    science = d["extractions"]
    hdr = d.get("primary_header")
    if _short_exposure(hdr, config):
        logger.info("skyPedestal: short exposure (< sky_pedestal_min_exptime); pedestal skipped "
                    "for %s", sky1d_file)
        return sky1d_file
    from llamas_pyjamas.Utils.utils import exposure_time
    apply_continuum_pedestal(science, config, metadata=d.get("metadata"),
                             frame_exptime=exposure_time(hdr, default=0.0))
    if hdr is not None:
        hdr["SKYPED"] = (True, "per-camera additive continuum pedestal subtracted")
        hdr["SKYPEDWN"] = (int(config.get("sky_pedestal_window", PEDESTAL_WINDOW)),
                           "pedestal continuum window (px)")
    out = sky1d_file.replace("_sky1d_extractions.pkl", "_sky1dped_extractions.pkl")
    if out == sky1d_file:
        out = sky1d_file.replace(".pkl", "_ped.pkl")
    save_extractions(science, primary_header=hdr, savefile=out)
    logger.info("skyPedestal: wrote %s", out)
    return out


def _rss_blank_mask(counts_cam, pct):
    """Array-based blank-fibre mask for one camera's RSS block: faintest ``pct`` percent of live
    fibres (brightness = summed counts; RSS carries no throughput, matching the pkl tp-absent path)."""
    bright = np.nan_to_num(row_total(np.asarray(counts_cam, float)))
    finite = np.isfinite(bright) & (bright != 0)
    if not finite.any():
        return finite
    cut = np.nanpercentile(bright[finite], float(pct))
    return finite & (bright <= cut)


def apply_pedestal_rss(rss_file, config, template_path=None):
    """RSS-domain continuum pedestal for the run-level (post-extraction) stage.

    The floor template needs ALL of a run's frames, so the pedestal cannot run inside the per-frame
    loop; this applies it to a base-sky per-channel RSS BEFORE the fibre-throughput flat (scattered
    light is not fibre-throughput-modulated, so pre-flat is the physically required placement).
    Same estimator math as the pkl path, per benchside.

    Modifies the SKY (+= pedestal) and SKYSUB (-= pedestal) planes in place and stamps SKYPED so a
    resume never double-applies. ``template_path`` overrides the config/shipped resolution for this
    file's channel. Returns rss_file (applied, skipped, or already-stamped)."""
    import os
    from astropy.io import fits
    from llamas_pyjamas.Utils.utils import exposure_time
    from llamas_pyjamas.Sky.skyFloorTemplate import load_template, read_template_bunit

    base = os.path.basename(rss_file)
    channel = next((c for c in ('red', 'green', 'blue') if f'_RSS_{c}' in base or f'_{c}.fits' in base), None)
    if channel is None:
        logger.warning("skyPedestal(rss): could not infer channel from %s; skipped", base)
        return rss_file

    scope = str(config.get("sky_pedestal_scope", DEFAULT_SCOPE)).lower()
    win = int(config.get("sky_pedestal_window", PEDESTAL_WINDOW))
    blank_pct = float(config.get("sky_pedestal_blank_pct", BLANK_PCT))
    slit_win = int(config.get("sky_pedestal_slit_window", SLIT_WINDOW))
    clip = bool(config.get("sky_pedestal_clip_negative", False))

    with fits.open(rss_file) as h:
        hdr = h[0].header
        if bool(hdr.get('SKYPED', False)):
            logger.info("skyPedestal(rss): %s already has SKYPED; skipped (idempotent)", base)
            return rss_file
        if _short_exposure(hdr, config):
            logger.info("skyPedestal(rss): short exposure; pedestal skipped for %s", base)
            return rss_file
        for ext in ('COUNTS', 'SKY', 'SKYSUB', 'FIBERMAP'):
            if ext not in h:
                logger.warning("skyPedestal(rss): %s missing %s; skipped", base, ext)
                return rss_file
        counts = np.asarray(h['COUNTS'].data, float)
        sky = np.asarray(h['SKY'].data, float)
        skysub = np.asarray(h['SKYSUB'].data, float)
        bs = np.array([str(b).strip() for b in h['FIBERMAP'].data['BENCHSIDE']])
        exptime = exposure_time(hdr, default=0.0)
        # Shared bad-pixel rule (bad MASK bits + zero-count pixels), for the per-fibre offset.
        from llamas_pyjamas.File.llamasRSS import bad_pixel_mask
        bad_pix = np.asarray(bad_pixel_mask(h), bool)

        # template-scope: resolve + load the per-camera templates (graceful fallback)
        tpl, bunit = {}, 'counts'
        if scope == 'template':
            path = template_path or resolve_template_path(config, channel)
            if not path:
                logger.warning("skyPedestal(rss): no template for %s; skipped", channel)
                return rss_file
            tpl = {cam: _clean_template(T) for cam, T in load_template(path, channel=channel).items()}
            bunit = read_template_bunit(path)

        n_cam = 0
        for cam in sorted(set(bs)):
            sel = np.where(bs == cam)[0]
            if sel.size == 0:
                continue
            c_cam = counts[sel]
            if not np.any(np.isfinite(c_cam)) or np.nanmax(np.abs(np.nan_to_num(c_cam))) == 0:
                continue
            s_cam = sky[sel]
            blank = _rss_blank_mask(c_cam, blank_pct)
            if scope == 'template':
                T = tpl.get(cam)
                if T is None or T.shape[0] != c_cam.shape[0]:
                    logger.warning("skyPedestal(rss): no matching template for %s %s; skipped",
                                   channel, cam)
                    continue
                if bunit == 'counts/s' and exptime and exptime > 0:
                    T = T * float(exptime)
                ped, _amp = estimate_template_pedestal(c_cam, s_cam, blank, T, cont_window=win)
            elif scope == 'edge':
                ped = np.zeros_like(c_cam)                 # the per-fibre offset below is the correction
            elif scope == 'slit':
                ped = estimate_slit_pedestal(c_cam, s_cam, blank, cont_window=win,
                                             slit_window=slit_win, clip_negative=clip)
            else:
                ped = estimate_pedestal(c_cam, s_cam, blank, cont_window=win, clip_negative=clip)
                ped = ped[None, :]
            sky[sel] = s_cam + ped
            skysub[sel] = skysub[sel] - ped
            if scope in EDGE_SCOPES and bool(config.get("sky_pedestal_edge_refine", True)):
                er = edge_refine_profile(c_cam, sky[sel], blank,
                                         window=int(config.get("sky_pedestal_edge_window", EDGE_WINDOW)),
                                         bad=bad_pix[sel])
                sky[sel] = sky[sel] + er[:, None]
                skysub[sel] = skysub[sel] - er[:, None]
            n_cam += 1

        h['SKY'].data = sky.astype(h['SKY'].data.dtype)
        h['SKYSUB'].data = skysub.astype(h['SKYSUB'].data.dtype)
        hdr['SKYPED'] = (True, "continuum pedestal / per-fibre offset subtracted (RSS stage)")
        hdr['SKYPEDSC'] = (scope, "pedestal scope")
        h.writeto(rss_file, overwrite=True)
    logger.info("skyPedestal(rss): applied scope=%s on %d cameras -> %s", scope, n_cam, base)
    return rss_file


def _resolve_or_build_template(channel, rss_files, config, out_dir, clobber):
    """Resolve the floor template for ``channel``: explicit config path -> per-run counts/sec
    template built from this run's base-sky RSS (if missing or clobber) -> shipped fallback -> None."""
    import os
    from llamas_pyjamas.Sky.skyFloorTemplate import build_floor_template, save_template
    cfg = config.get('sky_pedestal_template')
    if cfg:
        p = str(cfg).replace('{channel}', channel)
        if os.path.exists(p):
            return p
        logger.warning("skyPedestal(stage): configured sky_pedestal_template %s missing", p)
    per_run = os.path.join(out_dir, f'floor_template_cps_{channel}.fits')
    if os.path.exists(per_run) and not clobber:
        logger.info("skyPedestal(stage): reusing per-run template %s", per_run)
        return per_run
    try:
        tpl, diag = build_floor_template(rss_files, channel, per_second=True)
        save_template(per_run, tpl, diag, channel)
        logger.info("skyPedestal(stage): built per-run counts/sec template %s (%d frames)",
                    per_run, len(diag['frames']))
        return per_run
    except Exception as exc:                                # noqa: BLE001
        logger.warning("skyPedestal(stage): per-run template build failed for %s (%s); "
                       "trying shipped fallback", channel, exc)
    return resolve_template_path(config, channel)


def run_pedestal_stage(rss_files, config, out_dir):
    """Run-level (post-extraction) continuum-pedestal stage.

    Runs once every base-sky per-channel RSS exists, BEFORE the fibre-throughput flat. For each
    channel it resolves the template (config -> per-run counts/sec build if missing/clobber ->
    shipped fallback) and applies :func:`apply_pedestal_rss` to each RSS. Idempotent (SKYPED-stamped
    RSS are skipped), so it is resume-safe. ``rss_files``: the run's ``*_RSS_{channel}.fits``
    (pre fibre-flat).
    """
    import os
    from collections import defaultdict
    by_chan = defaultdict(list)
    for f in rss_files:
        b = os.path.basename(f)
        ch = next((c for c in ('red', 'green', 'blue') if f'_RSS_{c}' in b or f'_{c}.fits' in b), None)
        if ch:
            by_chan[ch].append(f)
    scope = str(config.get('sky_pedestal_scope', DEFAULT_SCOPE)).lower()
    clobber = bool(config.get('clobber', False))
    n = 0
    for ch, files in by_chan.items():
        template_path = None
        if scope == 'template':
            template_path = _resolve_or_build_template(ch, files, config, out_dir, clobber)
            if template_path is None:
                logger.warning("skyPedestal(stage): no template for %s; channel skipped", ch)
                continue
        for f in sorted(files):
            try:
                apply_pedestal_rss(f, config, template_path=template_path)
                n += 1
            except Exception as exc:                        # noqa: BLE001
                logger.warning("skyPedestal(stage): failed on %s (%s)", os.path.basename(f), exc)
    logger.info("skyPedestal(stage): pedestal applied to %d RSS files (scope=%s)", n, scope)
