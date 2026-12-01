"""pkl-domain (native-pixel / xshift) per-fibre OH sky-line refinement.

The base B-spline sky model (``skyModel_1d``) is built in the **xshift** coordinate, where each fibre's
sky lines are aligned to the pooled template by construction. The production *framework* refinement
(``Sky/skySubtract.py`` -> ``skyScale.scale_sky_per_fiber``) instead runs on the wavelength-resampled
RSS, so it re-encodes the per-fibre arc-solution (wavelength) error as a spurious fibre-to-fibre line
SHIFT -- a field-dependent artifact that does not average down in stacks.

This module runs that refinement in the pkl/extraction domain instead: the same style of per-fibre fit
(amplitude ``alpha`` + damped derivative shift/width basis) on the **native-pixel** ``counts - sky``
residual against the native ``sky`` template, so the derivative basis is d/d(native pixel) ~ d/d(xshift)
and the line is already aligned. The fitted line-only correction is folded into ``.sky``
(``sky += correction``) so the written RSS ``SKYSUB`` = ``counts - sky`` carries it. Reversible +
config-gated (``sky_line_refine``, default off).

An optional static per-slit-position LSF-residual template (:mod:`Sky.skyLineTemplate`) captures the
across-slit wing asymmetry the derivative terms leave behind.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.ndimage import label

from llamas_pyjamas.Sky.skyScale import _continuum, _line_mask

logger = logging.getLogger(__name__)

# defaults (pkl/native-pixel domain)
CONT_WIN = 6          # rolling-median continuum half-width (px); 2*win+1 kernel
SIGDETECT = 5.0       # OH-line detection sigma on the sky template
PAD = 3               # pixels of wing added on each side of a detected line segment
AMP_FLOOR = 50.0      # min line amplitude (counts) to refine a segment
AMP_CLIP = 0.6        # clip |alpha| (amplitude residual as a fraction of the line)
CORE_EXCLUDE = 0      # exclude ±this many peak pixels from the fit (0 = off; >0 under-determines
                     # alpha and does not fix the ringing)
DERIV_RIDGE = 0.0     # optional ridge on the derivative (β,γ) columns (0 = plain lstsq)


def _cfg(config, key, default):
    if config is None:
        return default
    try:
        return config.get(key, default)
    except AttributeError:
        return getattr(config, key, default)


_OH_ATLAS = None


def _load_oh_atlas():
    """Cached pypeit Rousselot OH atlas: (wavelength[Angstrom], flux). Native units are microns."""
    global _OH_ATLAS
    if _OH_ATLAS is None:
        from pypeit import wavemodel
        wv, fx = wavemodel.oh_lines()
        _OH_ATLAS = (np.asarray(wv, float) * 1e4, np.asarray(fx, float))
    return _OH_ATLAS


def oh_atlas_mask(wave_1d, pad=PAD, flux_frac=3e-4):
    """Boolean OH-line-pixel mask from the pypeit OH atlas mapped onto this fibre's wavelength grid.

    Uses atlas lines within the fibre's range with flux >= ``flux_frac`` x max flux; masks +/- ``pad``
    pixels around each line's nearest pixel. The OH forest has a huge dynamic range, so ``flux_frac``
    must be small (default 3e-4) to reach the faint lines that still matter after the bright ones.
    NB: on a high-S/N sky template sigdetect is already as clean; the atlas is mainly for use when
    the template is low-S/N."""
    wave = np.asarray(wave_1d, float)
    n = wave.size
    m = np.zeros(n, bool)
    g = np.isfinite(wave)
    if g.sum() < 10:
        return m
    gi = np.where(g)[0]
    wg = wave[gi]
    order = np.argsort(wg)
    wg_s, gi_s = wg[order], gi[order]
    wA, fx = _load_oh_atlas()
    sel = (wA >= wg_s[0]) & (wA <= wg_s[-1]) & (fx >= flux_frac * np.nanmax(fx))
    for wl in wA[sel]:
        j = int(np.searchsorted(wg_s, wl))
        j = min(max(j, 1), wg_s.size - 1)
        k = gi_s[j] if abs(wg_s[j] - wl) < abs(wg_s[j - 1] - wl) else gi_s[j - 1]
        m[max(0, k - pad):min(n, k + pad + 1)] = True
    return m


def refine_fibre(counts_1d, sky_1d, *, cont_win=CONT_WIN, sigdetect=SIGDETECT, pad=PAD,
                 amp_floor=AMP_FLOOR, amp_clip=AMP_CLIP, deriv=True,
                 xshift_1d=None, tprof=None, offgrid=None, tmpl_clip=(-1.0, 3.0),
                 core_exclude=CORE_EXCLUDE, deriv_ridge=DERIV_RIDGE, include_width=True,
                 line_mask=None):
    """Per-line OH residual correction for one fibre (native pixels / xshift domain).

    Detects OH lines in the base ``sky`` template (or uses an externally supplied ``line_mask`` of
    OH-line pixels, e.g. from a curated atlas mapped through the wavelength solution — cleaner and more
    consistent than sigdetect), then for EACH line segment independently fits the
    base sky-subtracted residual ``counts - sky`` to the local line shape and its pixel-space
    derivatives ``d ~ alpha*S + beta*S'`` (per-line, unlike the RSS framework's single global per-fibre
    fit). When a static LSF-residual template ``tprof`` (on ``offgrid``, from :mod:`Sky.skyLineTemplate`)
    and ``xshift_1d`` are given, a ``delta * amp * T(xshift-line_centre)`` term REPLACES the width
    ``gamma*S''`` term (the empirical template subsumes it) with a per-line fitted, clipped amplitude
    ``delta``. Returns a (n_pix,) additive correction to ADD to the sky model (line-localised).
    """
    c = np.asarray(counts_1d, float); s = np.asarray(sky_1d, float)
    n = s.size
    corr = np.zeros(n)
    fin = np.isfinite(c) & np.isfinite(s)
    if fin.sum() < 20:
        return corr
    use_T = tprof is not None and xshift_1d is not None and offgrid is not None
    xs = np.asarray(xshift_1d, float) if use_T else None
    s_line = s - _continuum(np.where(fin, s, 0.0), cont_win)
    if line_mask is not None:
        mask = np.asarray(line_mask, bool) & fin              # curated (atlas) OH-line pixels
    else:
        mask = _line_mask(s_line, sigdetect) & fin            # sigdetect on the sky template
    if not mask.any():
        return corr
    lab, nlab = label(mask)
    resid = c - s                                             # base sky-subtracted residual
    for k in range(1, nlab + 1):
        idx = np.where(lab == k)[0]
        lo = max(0, idx[0] - pad); hi = min(n, idx[-1] + 1 + pad)
        seg = np.arange(lo, hi)
        sl = s_line[seg]
        amp = np.nanmax(sl)
        if not np.isfinite(amp) or amp < amp_floor:
            continue
        d = resid[seg]
        good = np.isfinite(d) & np.isfinite(sl)
        if good.sum() < 5:
            continue
        # Optionally exclude the ±core_exclude peak pixels from the FIT (not the correction), so the
        # high-freq terms (γ·S″, δ·T) cannot chase a bright line's sharp core.
        peak = int(np.nanargmax(sl))
        fit_good = good.copy()
        if core_exclude > 0:
            c0 = max(0, peak - core_exclude); c1 = min(seg.size, peak + core_exclude + 1)
            fit_good[c0:c1] = False
            if fit_good.sum() < 4:
                fit_good = good
        # --- Phase A: alpha (amplitude) + beta (shift) [+ gamma (width)] + continuum nuisance ---
        cols = [sl]
        gamma_col = -1
        if deriv:
            cols.append(np.gradient(sl))                      # beta (shift)
            if include_width:
                cols.append(np.gradient(np.gradient(sl)))     # gamma (width) — the ringing source
                gamma_col = len(cols) - 1
        n_corr = len(cols)
        xr = np.arange(seg.size, dtype=float); xr -= xr.mean()
        cols += [np.ones_like(sl), xr]                        # continuum nuisance: ABSORBED, NOT applied
        B = np.column_stack(cols)
        A = B[fit_good]; y = d[fit_good]
        try:
            if deriv_ridge > 0 and gamma_col >= 0:
                M = A.T @ A
                M[gamma_col, gamma_col] += deriv_ridge * M[gamma_col, gamma_col]   # ridge gamma ONLY
                coef = np.linalg.solve(M, A.T @ y)
            else:
                coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        except np.linalg.LinAlgError:
            continue
        coef = np.asarray(coef, float)
        coef[0] = float(np.clip(coef[0], -amp_clip, amp_clip))   # clip amplitude residual
        cA = B[:, :n_corr] @ coef[:n_corr]                    # Phase-A line correction
        corr[seg] += cA
        # --- Phase B: fit the static LSF-residual template amplitude on the Phase-A LEFTOVER ---
        # (two-stage: keeps gamma; delta is a single well-determined param on what Phase A leaves)
        if use_T and np.all(np.isfinite(xs[seg])):
            x0 = xs[seg][peak]                                # line centre in xshift
            t_col = amp * np.interp(xs[seg] - x0, offgrid, tprof, left=0.0, right=0.0)
            rA = d - cA
            gg = fit_good & np.isfinite(t_col)                # same excluded core
            den = float(np.dot(t_col[gg], t_col[gg]))
            if den > 0:
                delta = float(np.clip(np.dot(rA[gg], t_col[gg]) / den, tmpl_clip[0], tmpl_clip[1]))
                corr[seg] += delta * t_col
    return corr


def refine_sky_lines_pkl(science, config, metadata=None, templates=None, offgrid=None):
    """Refine per-fibre OH-line residuals in the pkl/xshift domain (in place on each camera's ``.sky``).

    ``science`` is the list of per-camera extraction objects from a sky-subtracted pkl (``.sky`` already
    populated by ``skyModel_1d``; ``.counts`` present). For each live fibre :func:`refine_fibre` fits the
    per-line residual in NATIVE pixels and the correction is added to ``.sky`` so the written RSS
    ``SKYSUB = counts - sky`` carries it. Blue skips the derivative (amplitude-only) by default.

    ``templates`` (``{channel: {benchside: (n_slitbin, n_off)}}`` from
    :func:`Sky.skyLineTemplate.load_template`, keyed by channel since a benchside like ``1A`` exists in
    every channel) and ``offgrid`` enable the Phase-B static LSF-residual template: each fibre's slit-bin
    profile is passed to :func:`refine_fibre` and fit with a per-line amplitude. Returns ``science``
    (mutated); each camera gets ``.sky_line_refine`` ((n_fib,n_pix)) for provenance.
    """
    cont_win = int(_cfg(config, "sky_line_cont_window", CONT_WIN))
    sigdet = float(_cfg(config, "sky_line_sigdetect", SIGDETECT))
    amp_clip = float(_cfg(config, "sky_line_amp_clip", AMP_CLIP))
    core_excl = int(_cfg(config, "sky_line_core_exclude", CORE_EXCLUDE))
    deriv_ridge = float(_cfg(config, "sky_line_deriv_ridge", DERIV_RIDGE))
    skip_deriv = [str(c).lower() for c in _cfg(config, "sky_line_deriv_skip_colors", ["blue"])]
    n_applied = 0
    for j, e in enumerate(science):
        sky = getattr(e, "sky", None)
        counts = getattr(e, "counts", None)
        if sky is None or counts is None:
            continue
        sky = np.asarray(sky, float); counts = np.asarray(counts, float)
        if not np.any(np.isfinite(sky)) or np.nanmax(np.abs(np.nan_to_num(sky))) == 0:
            continue                                          # placeholder / missing camera
        md = metadata[j] if metadata is not None and j < len(metadata) else {}
        color = str(md.get("channel", getattr(e, "channel", ""))).lower()
        deriv = color not in skip_deriv
        cam = f"{md.get('bench', getattr(e, 'bench', ''))}{md.get('side', getattr(e, 'side', ''))}"
        T = templates.get(color, {}).get(cam) if templates is not None else None
        xshift = np.asarray(e.xshift, float) if T is not None and hasattr(e, "xshift") else None
        nfib = sky.shape[0]
        corr = np.zeros_like(sky)
        for fb in range(nfib):
            tprof = None
            if T is not None:
                sb = min(T.shape[0] - 1, int((fb / max(1, nfib - 1)) * T.shape[0]))
                tprof = T[sb]
            corr[fb] = refine_fibre(counts[fb], sky[fb], cont_win=cont_win, sigdetect=sigdet,
                                    amp_clip=amp_clip, deriv=deriv, core_exclude=core_excl,
                                    deriv_ridge=deriv_ridge,
                                    xshift_1d=(xshift[fb] if xshift is not None else None),
                                    tprof=tprof, offgrid=offgrid)
        e.sky = sky + corr
        e.sky_line_refine = corr
        n_applied += 1
    logger.info("skyLineRefine: pkl-domain per-line OH refinement on %d/%d cameras (template=%s)",
                n_applied, len(science), templates is not None)
    return science


#: Header key recording the template file applied, per channel.
TEMPLATE_KEYS = {"blue": "SKYLTMPB", "green": "SKYLTMPG", "red": "SKYLTMPR"}


def _template_paths(tpath, header=None):
    """``{channel: path}`` for ``config['sky_line_template']``: a path with a ``{channel}``
    placeholder, or ``auto`` for the packaged template nearest the frame's DATE-OBS (same extraction
    method preferred; see :func:`Sky.skyLineTemplate.select_packaged_template`)."""
    if str(tpath).strip().lower() == "auto":
        from llamas_pyjamas.Sky.skyLineTemplate import select_packaged_template
        hdr = header if header is not None else {}
        out = {}
        for chan in ("green", "red", "blue"):
            p, warns = select_packaged_template(chan, hdr.get("DATE-OBS"), hdr.get("EXTMETH"))
            for w in warns:
                logger.warning("skyLineRefine: %s", w)
            if p:
                out[chan] = p
        return out
    return {chan: (tpath.format(channel=chan) if "{channel}" in str(tpath) else tpath)
            for chan in ("green", "red", "blue")}


def _load_channel_templates(config, header=None):
    """Load per-channel LSF-residual templates from ``config['sky_line_template']`` (a path with a
    ``{channel}`` placeholder, or ``auto``). Returns ``({channel: {cam: T}}, offgrid, {channel: path})``,
    with ``(None, None, {})`` when no template applies."""
    import os
    tpath = _cfg(config, "sky_line_template", None)
    if not tpath:
        return None, None, {}
    from llamas_pyjamas.Sky.skyLineTemplate import load_template
    templates = {}; offgrid = None; used = {}
    for chan, p in _template_paths(tpath, header).items():
        if os.path.exists(p):
            try:
                t, off = load_template(p, chan)
                templates[chan] = t; offgrid = off; used[chan] = p
            except Exception as exc:                          # noqa: BLE001
                logger.warning("skyLineRefine: failed to load template %s (%s)", p, exc)
    return (templates or None), offgrid, used


def apply_line_refine_file(pkl_file, config):
    """Load a ``*_sky1d[...]_extractions.pkl``, apply :func:`refine_sky_lines_pkl`, save a new pkl.

    Thin pkl-I/O wrapper for the pipeline (mirrors ``skyPedestal.apply_pedestal_file``). Loads the static
    LSF-residual template per channel from ``config['sky_line_template']`` if set. Returns the path to the
    written ``*_lr_extractions.pkl``. Leaves the input untouched so the step is reversible.
    """
    import os
    from llamas_pyjamas.Extract.extractLlamas import ExtractLlamas, save_extractions
    d = ExtractLlamas.loadExtraction(pkl_file)
    science = d["extractions"]
    hdr = d.get("primary_header")
    templates, offgrid, used = _load_channel_templates(config, hdr)
    refine_sky_lines_pkl(science, config, metadata=d.get("metadata"),
                         templates=templates, offgrid=offgrid)
    if hdr is not None:
        hdr["SKYLR"] = (True, "pkl-domain (xshift) OH-line refinement applied")
        hdr["SKYLRTMP"] = (templates is not None, "LSF-residual template applied")
        for chan, p in used.items():
            hdr[TEMPLATE_KEYS[chan]] = (os.path.basename(p)[-68:], f"LSF template, {chan}")
    if "_extractions.pkl" in pkl_file:
        out = pkl_file.replace("_extractions.pkl", "_lr_extractions.pkl")
    else:
        out = pkl_file.replace(".pkl", "_lr.pkl")
    save_extractions(science, primary_header=hdr, savefile=out)
    logger.info("skyLineRefine: wrote %s", out)
    return out
