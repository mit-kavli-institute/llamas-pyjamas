"""Night-sky superflat: a per-fibre scale ``s_i`` on the twilight fibre flat.

The fibre flat is ``C_i(lambda) = W_i(lambda) * T_i`` (:mod:`Flat.fibreFlat`). The twilight
supplies the colour shape ``W_i`` well, but its level ``T_i`` is off by a few percent (steps
between bench sides, a left-right tilt across the IFU, slit-end fibres such as 4A 291-299). The
superflat measures each fibre's level ``s_i`` relative to ``C_i`` in the night sky of the run's
own science frames, and the flat becomes ``C_i * s_i``. ``s_i = 1`` is the twilight flat exactly,
which is also the fallback, on the same code path.

Measurement, per channel:

1. :func:`fibre_levels`: each fibre's sky level in one frame, after dividing by its twilight
   ``C_i``, over the channel's clean window (:data:`CLEAN_WINDOWS`), with the sky lines masked
   by wavelength (:func:`sky_line_pixels`).
2. The levels of each frame are normalised to their median over fibres.
3. Object seeds per frame (:func:`object_seeds`): fibres more than :data:`OBJ_NSIG` robust sigma
   above their bench side's median.
4. Cross-field test (:func:`released_fibres`): frames are grouped into fields by pointing
   (:func:`group_fields`). A seeded fibre whose excess agrees between all fields within
   :data:`TOL` in every channel is structure of the flat, not an object, and is released.
   Released fibres are never masked, not even as neighbours.
5. The mask is the unreleased seeds grown by :data:`GROW` fibre spacings (:func:`object_mask`).
6. ``s_i`` is the median over frames of the unmasked normalised levels; fibres with too few
   unmasked frames take their bench side's median (:func:`combine_levels`). ``s`` has median 1
   over each channel, so the channel's sensitivity does not move.

``s_i`` is stored as its bench-side part times the part within the bench side
(``SCALE = SCALE_BENCH * SCALE_FIBRE`` in ``superflat_scale.fits``), so a per-frame bench-side
level can be added later without changing the fibre-to-fibre part.

Products (:func:`run_superflat_stage`): ``superflat_scale.fits`` (one table per channel) and
``fibre_flat_corrections.fits`` holding ``C_i * s_i``; the twilight-only flat is kept beside it as
``fibre_flat_corrections_twilight.fits`` and the superflat is always built from that copy, so a
second application never multiplies ``s_i`` in twice.
"""

import logging
import os
import shutil
import warnings
from datetime import datetime

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree

from llamas_pyjamas.Flat.fibreFlat import CORRECTION_CLAMP, FFVER
from llamas_pyjamas.Utils.deadfibers import live_fibre_ids
from llamas_pyjamas.Utils.recipes import check_recipe, stamp_recipe

logger = logging.getLogger(__name__)

CHANNELS = ('blue', 'green', 'red')
BENCHSIDES = tuple(f"{b}{s}" for b in '1234' for s in 'AB')

# Clean part of each band (A), where the sky continuum is measured. Blue above 3840 (faint and
# stripy below); green the middle third (avoids the 2B red-end excess light); red the central
# 75% (its stripes do not depend on wavelength).
CLEAN_WINDOWS = {'blue': (3840.0, 4630.0), 'green': (5550.0, 6160.0), 'red': (7150.0, 9600.0)}
# Sky lines: the channel's median sky on a LINE_GRID_STEP grid, more than OH_CUT above a running
# median of LINE_CONT_POINTS grid points, grown by +-LINE_PAD A. By wavelength, not by column:
# masking detector columns leaves row streaks.
OH_CUT = 0.15
LINE_PAD = 3.0
LINE_GRID_STEP = 0.25
LINE_CONT_POINTS = 801
# A fibre needs this many good pixels in the window to have a level.
MIN_PIXELS = 100
# Objects: seeds above OBJ_NSIG robust sigma of the bench-side-normalised levels, grown by GROW
# fibre spacings; released when their excess agrees between fields within TOL.
OBJ_NSIG = 3.0
GROW = 1.5
TOL = 0.05
# A fibre needs min(MIN_FRAMES, n_frames - 1) (at least 1) unmasked frames, else it takes its
# bench side's median.
MIN_FRAMES = 3
# When the superflat is built from the run: frames of at least MIN_EXPTIME s, at least
# MIN_BUILD_FRAMES of them in at least MIN_BUILD_FIELDS fields. Frames more than
# FIELD_SEPARATION_ARCSEC apart are different fields.
MIN_EXPTIME = 900.0
MIN_BUILD_FRAMES = 3
MIN_BUILD_FIELDS = 2
FIELD_SEPARATION_ARCSEC = 10.0

SUPERFLAT_MODES = ('auto', 'off')
SFLAT_SOURCES = ('run', 'none')
SCALE_FILE = 'superflat_scale.fits'
SCALE_COLUMNS = ('BENCHSIDE', 'FIBER_ID', 'SCALE', 'SCALE_BENCH', 'SCALE_FIBRE', 'NOISE',
                 'NFRAMES', 'RELEASED', 'FILLED')


# ──────────────────────────────────────────────────────────────────────────────
# Measurement (pure functions on arrays)
# ──────────────────────────────────────────────────────────────────────────────

def _nanmedian(a, axis=None, **kw):
    """np.nanmedian without the all-NaN-slice warning (the result there is NaN)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(a, axis=axis, **kw)


def sky_line_pixels(values, wave, channel):
    """Pixels inside sky lines, by wavelength: a boolean array the shape of ``values``.

    ``values`` (fibres x pixels, NaN where bad) is put on a ``LINE_GRID_STEP`` grid covering the
    channel's clean window plus half the running-median width on each side. Each fibre is
    divided by its median, and the median over fibres is the channel's sky. Where that is more
    than ``OH_CUT`` above its ``LINE_CONT_POINTS``-point running median there is a line; lines
    are grown by ``LINE_PAD`` A. Pass the whole channel (all cameras) so the sky is well measured.
    """
    values = np.asarray(values, dtype=float)
    wave = np.asarray(wave, dtype=float)
    out = np.zeros(values.shape, dtype=bool)
    good = np.isfinite(values) & np.isfinite(wave) & (wave > 0)
    if not good.any():
        return out
    lo, hi = CLEAN_WINDOWS[channel]
    half = 0.5 * LINE_CONT_POINTS * LINE_GRID_STEP
    g0, g1 = max(lo - half, wave[good].min()), min(hi + half, wave[good].max())
    if g1 - g0 < 10 * LINE_GRID_STEP:
        return out
    grid = np.arange(g0, g1, LINE_GRID_STEP)
    G = np.full((values.shape[0], grid.size), np.nan)
    for j in range(values.shape[0]):
        ok = good[j]
        if ok.sum() > MIN_PIXELS:
            o = np.argsort(wave[j][ok])
            G[j] = np.interp(grid, wave[j][ok][o], values[j][ok][o], left=np.nan, right=np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        S = _nanmedian(G / _nanmedian(G, axis=1, keepdims=True), axis=0)
    if not np.any(np.isfinite(S)):
        return out
    cont = median_filter(np.nan_to_num(S, nan=float(_nanmedian(S))), size=LINE_CONT_POINTS,
                         mode='nearest')
    with np.errstate(invalid='ignore', divide='ignore'):
        peak = S / cont > 1.0 + OH_CUT
    pad = 2 * int(round(LINE_PAD / LINE_GRID_STEP)) + 1
    line = np.convolve(peak, np.ones(pad), mode='same') > 0
    return np.interp(np.where(np.isfinite(wave), wave, 0.0), grid, line.astype(float),
                     left=0.0, right=0.0) > 0


def fibre_levels(counts, wave, mask, correction, channel):
    """Sky level and its fractional noise for each fibre (row) of one frame.

    ``counts``: raw extracted counts (no throughput correction), fibres x pixels; ``wave`` the
    same shape; ``mask`` True on bad pixels; ``correction`` each row's twilight fibre flat
    ``C_i`` on the same pixels (NaN rows: no flat, no level). The counts are divided by ``C_i``,
    so the level is what the twilight flat leaves. Only the channel's clean window is used,
    with the sky lines masked by wavelength (:func:`sky_line_pixels`, built from the rows given,
    so pass the whole channel). Level = median of the surviving pixels; noise = 1.4826 x the
    median absolute neighbour difference / sqrt(2) x 1.2533 / sqrt(N) / level.

    Returns ``(level, noise)``, NaN for fibres with fewer than ``MIN_PIXELS`` good pixels.
    """
    counts = np.asarray(counts, dtype=float)
    wave = np.asarray(wave, dtype=float)
    correction = np.asarray(correction, dtype=float)
    bad = (np.asarray(mask, dtype=bool) | ~np.isfinite(counts) | (counts == 0)
           | ~np.isfinite(wave) | (wave <= 0) | ~np.isfinite(correction) | (correction <= 0))
    with np.errstate(invalid='ignore', divide='ignore'):
        raw = np.where(bad, np.nan, counts / np.where(bad, 1.0, correction))
    lo, hi = CLEAN_WINDOWS[channel]
    lines = sky_line_pixels(raw, wave, channel)
    raw[lines | ~(wave >= lo) | ~(wave <= hi)] = np.nan
    n = np.sum(np.isfinite(raw), axis=1)
    level = _nanmedian(raw, axis=1)
    sig = 1.4826 * _nanmedian(np.abs(np.diff(raw, axis=1)), axis=1) / np.sqrt(2)
    with np.errstate(invalid='ignore', divide='ignore'):
        noise = 1.2533 * sig / np.sqrt(np.maximum(n, 1)) / level
    keep = (n >= MIN_PIXELS) & np.isfinite(level) & (level > 0)
    return np.where(keep, level, np.nan), np.where(keep, noise, np.nan)


def bench_side_ratio(values, benchside):
    """``values`` divided by the median of its bench side."""
    values = np.asarray(values, dtype=float)
    benchside = np.asarray(benchside)
    med = np.full(values.shape, np.nan)
    for b in np.unique(benchside):
        sel = benchside == b
        med[sel] = _nanmedian(values[sel])
    with np.errstate(invalid='ignore', divide='ignore'):
        return values / med


def object_seeds(norm, benchside, nsig=OBJ_NSIG):
    """Object candidates in one frame: ``(seeds, excess)``.

    ``excess`` is the frame's normalised level over its bench side's median; seeds are fibres
    more than ``nsig`` robust sigma (1.4826 x MAD about 1, over the channel) above 1.
    """
    excess = bench_side_ratio(norm, benchside)
    sig = 1.4826 * _nanmedian(np.abs(excess - 1))
    return np.nan_to_num(excess, nan=1.0) > 1 + nsig * sig, excess


def _separation_arcsec(p, q):
    ra1, de1, ra2, de2 = np.radians([p[0], p[1], q[0], q[1]])
    c = (np.sin(de1) * np.sin(de2) + np.cos(de1) * np.cos(de2) * np.cos(ra1 - ra2))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))) * 3600.0)


def group_fields(pointings, separation_arcsec=FIELD_SEPARATION_ARCSEC):
    """Field number of each frame from its pointing ``(ra_deg, dec_deg)`` (or None).

    A frame joins the first field whose first frame lies within ``separation_arcsec``; else it
    starts a new field. Frames without a pointing form one field of their own.
    """
    firsts, out, unknown = [], [], None
    for p in pointings:
        if p is None or not np.all(np.isfinite(p[:2])):
            if unknown is None:
                unknown = len(firsts)
                firsts.append(None)
            out.append(unknown)
            continue
        for k, q in enumerate(firsts):
            if q is not None and _separation_arcsec(p, q) <= separation_arcsec:
                out.append(k)
                break
        else:
            out.append(len(firsts))
            firsts.append(p)
    return out


def released_fibres(keys, excess, seeds, fields, tol=TOL):
    """Seeded fibres that are flat structure, not objects: a set of ``(benchside, fibre_id)``.

    ``keys[c]`` lists the ``(benchside, fibre_id)`` of channel ``c``'s columns; ``excess[c]`` and
    ``seeds[c]`` are frames x fibres (:func:`object_seeds`); ``fields`` the field of each frame.
    A fibre seeded in any frame and channel is released when, in every channel that measures it
    in at least two fields, its median excess per field agrees between all fields within ``tol``.
    Needs at least two fields; with one, nothing is released.
    """
    fields = np.asarray(fields)
    ufields = np.unique(fields)
    if ufields.size < 2:
        return set()
    seeded, verdict = set(), {}
    for c in keys:
        wf = np.array([_nanmedian(np.asarray(excess[c])[fields == f], axis=0) for f in ufields])
        n_meas = np.sum(np.isfinite(wf), axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            spread = np.nanmax(wf, axis=0) - np.nanmin(wf, axis=0)
        flagged = np.any(np.asarray(seeds[c]), axis=0)
        for k, fl, sp, nm in zip(keys[c], flagged, spread, n_meas):
            if fl:
                seeded.add(k)
            if nm >= 2:
                verdict.setdefault(k, []).append(bool(sp < tol))
    return {k for k in seeded if verdict.get(k) and all(verdict[k])}


def fibre_positions(benchside, fiber_id):
    """IFU ``(x, y)`` of each fibre from the fibre map (NaN where it is not in the map)."""
    from llamas_pyjamas.Image.WhiteLightModule import fibermap_lut
    lut = {(str(b).strip(), int(f)): (float(x), float(y)) for b, f, x, y in
           zip(fibermap_lut['bench'], fibermap_lut['fiber'], fibermap_lut['xpos'],
               fibermap_lut['ypos'])}
    xy = np.array([lut.get((str(b).strip(), int(f)), (np.nan, np.nan))
                   for b, f in zip(benchside, fiber_id)], dtype=float).reshape(-1, 2)
    return xy[:, 0], xy[:, 1]


def neighbours(x, y, grow=GROW):
    """For each fibre, the fibres within ``grow`` lattice spacings (itself included)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    out = [[i] for i in range(x.size)]
    if ok.sum() < 2:
        return out
    idx = np.where(ok)[0]
    pts = np.c_[x[ok], y[ok]]
    tree = cKDTree(pts)
    pitch = float(np.median(tree.query(pts, k=2)[0][:, 1]))
    for i, nb in zip(idx, tree.query_ball_point(pts, r=grow * pitch * (1 + 1e-6))):
        out[i] = [int(idx[j]) for j in nb]
    return out


def object_mask(seeds, released, nbr):
    """Fibres masked in one frame: unreleased seeds and their neighbours, never a released fibre."""
    released = np.asarray(released, dtype=bool)
    bad = np.zeros(released.size, dtype=bool)
    for i in np.where(np.asarray(seeds, dtype=bool) & ~released)[0]:
        bad[nbr[i]] = True
    return bad & ~released


def combine_levels(norm, masks, noise, benchside, min_frames=MIN_FRAMES):
    """``s_i`` from the frames' normalised levels: the median over unmasked frames.

    ``norm``, ``masks`` and ``noise`` are frames x fibres. Fibres with fewer than
    ``min(min_frames, n_frames - 1)`` (at least 1) unmasked frames take their bench side's
    median. ``s`` is normalised to median 1. Returns a dict of arrays: ``scale``,
    ``scale_bench`` (bench-side median of ``scale``), ``scale_fibre`` (``scale / scale_bench``),
    ``noise`` (from the frames' pixel noise; 0 for filled fibres), ``nframes``, ``filled``.
    """
    norm = np.asarray(norm, dtype=float)
    masks = np.asarray(masks, dtype=bool)
    benchside = np.asarray(benchside)
    R = np.where(masks, np.nan, norm)
    N = np.where(masks | ~np.isfinite(R), np.nan, np.asarray(noise, dtype=float))
    n = np.sum(np.isfinite(R), axis=0)
    s = _nanmedian(R, axis=0)
    s_noise = ((1.2533 if norm.shape[0] > 2 else 1.0)
               * np.sqrt(np.nansum(N ** 2, axis=0)) / np.maximum(n, 1))
    min_n = min(int(min_frames), max(1, norm.shape[0] - 1))
    filled = (n < min_n) | ~np.isfinite(s)
    for b in np.unique(benchside):
        sel = benchside == b
        med = _nanmedian(s[sel & ~filled]) if np.any(sel & ~filled) else np.nan
        s[sel & filled] = med
    s = np.where(np.isfinite(s), s, _nanmedian(s))
    s = np.where(np.isfinite(s), s, 1.0)
    s = s / np.median(s)
    s_noise = np.where(filled, 0.0, s_noise)
    bench = np.empty_like(s)
    for b in np.unique(benchside):
        sel = benchside == b
        bench[sel] = np.median(s[sel])
    return {'scale': s, 'scale_bench': bench, 'scale_fibre': s / bench, 'noise': s_noise,
            'nframes': n.astype(int), 'filled': filled}


def build_superflat(keys, frame_levels, fields, flat_frames=None):
    """The superflat of each channel from per-frame fibre levels.

    ``keys[c]`` is ``(benchside, fibre_id)`` arrays defining channel ``c``'s fibres;
    ``frame_levels[f][c]`` is ``(level, noise)`` aligned to them (NaN where not measured);
    ``fields[f]`` the field of frame ``f``. Every frame takes part in the object seeds and the
    cross-field test; ``s_i`` is the median over ``flat_frames`` (indices; default all).

    Returns ``(tables, info)``: ``tables[c]`` holds the columns of ``superflat_scale.fits``
    (:data:`SCALE_COLUMNS`) as arrays; ``info`` has ``released`` (the released keys),
    ``nbr[c]`` (neighbour lists) and ``seeds[c]`` / ``norm[c]`` (frames x fibres), for QA.
    """
    n_frames = len(frame_levels)
    flat_frames = list(range(n_frames)) if flat_frames is None else list(flat_frames)
    chans = [c for c in CHANNELS if c in keys]
    key_list, norm, noise, seeds, excess = {}, {}, {}, {}, {}
    for c in chans:
        bs, fid = (np.asarray(a) for a in keys[c])
        key_list[c] = [(str(b).strip(), int(i)) for b, i in zip(bs, fid)]
        L = np.array([np.asarray(fl[c][0], float) if c in fl else np.full(len(bs), np.nan)
                      for fl in frame_levels]).reshape(n_frames, len(bs))
        E = np.array([np.asarray(fl[c][1], float) if c in fl else np.full(len(bs), np.nan)
                      for fl in frame_levels]).reshape(n_frames, len(bs))
        with np.errstate(invalid='ignore', divide='ignore'):
            norm[c] = L / _nanmedian(L, axis=1, keepdims=True)
        noise[c] = E
        sx = [object_seeds(norm[c][f], bs) for f in range(n_frames)]
        seeds[c] = np.array([s for s, _ in sx]).reshape(n_frames, len(bs))
        excess[c] = np.array([e for _, e in sx]).reshape(n_frames, len(bs))
    released = released_fibres(key_list, excess, seeds, fields)
    tables, nbrs = {}, {}
    for c in chans:
        bs, fid = (np.asarray(a) for a in keys[c])
        rel = np.array([k in released for k in key_list[c]], dtype=bool)
        nbrs[c] = neighbours(*fibre_positions(bs, fid))
        masks = np.array([object_mask(seeds[c][f], rel, nbrs[c]) for f in flat_frames]
                         ).reshape(len(flat_frames), len(bs))
        comb = combine_levels(norm[c][flat_frames], masks, noise[c][flat_frames], bs)
        tables[c] = {'BENCHSIDE': np.array([k[0] for k in key_list[c]]),
                     'FIBER_ID': np.array([k[1] for k in key_list[c]], dtype=int),
                     'SCALE': comb['scale'], 'SCALE_BENCH': comb['scale_bench'],
                     'SCALE_FIBRE': comb['scale_fibre'], 'NOISE': comb['noise'],
                     'NFRAMES': comb['nframes'], 'RELEASED': rel, 'FILLED': comb['filled']}
    return tables, {'released': released, 'nbr': nbrs, 'seeds': seeds, 'norm': norm}


# ──────────────────────────────────────────────────────────────────────────────
# Files
# ──────────────────────────────────────────────────────────────────────────────

def twilight_corrections_path(corrections_file):
    """``fibre_flat_corrections_twilight.fits`` beside ``fibre_flat_corrections.fits``."""
    base, ext = os.path.splitext(corrections_file)
    return f"{base}_twilight{ext}"


def load_corrections(corrections_file):
    """The flat's fibres and rows: ``(keys, rows)``.

    ``keys[c]`` = ``(benchside, fibre_id)`` arrays of channel ``c``; ``rows`` maps
    ``(channel, benchside, fibre_id)`` to ``(correction, wave)``.
    """
    keys, rows = {}, {}
    with fits.open(corrections_file) as hdul:
        for ext in hdul[1:]:
            if ext.header.get('EXTNAME', '').endswith('_REF') or 'CHANNEL' not in ext.header:
                continue
            c = str(ext.header['CHANNEL']).strip().lower()
            bs = f"{str(ext.header['BENCH']).strip()}{str(ext.header['SIDE']).strip()}"
            fids = np.asarray(ext.data['FIBER_ID'], dtype=int)
            corr = np.asarray(ext.data['CORRECTION'], dtype=float)
            wave = np.asarray(ext.data['WAVE'], dtype=float)
            b0, f0 = keys.get(c, ([], []))
            keys[c] = (list(b0) + [bs] * len(fids), list(f0) + list(fids))
            for j, fid in enumerate(fids):
                rows[(c, bs, int(fid))] = (corr[j], wave[j])
    keys = {c: (np.array(b), np.array(f, dtype=int)) for c, (b, f) in keys.items()}
    return keys, rows


def _correction_row(rows, key, wave_row):
    entry = rows.get(key)
    if entry is None:
        return np.full(len(wave_row), np.nan)
    corr, cwave = entry
    if len(corr) == len(wave_row):
        return corr
    ok = np.isfinite(cwave) & np.isfinite(corr)
    if ok.sum() < 2:
        return np.full(len(wave_row), np.nan)
    return np.interp(wave_row, cwave[ok], corr[ok], left=np.nan, right=np.nan)


def measure_extraction(extraction, keys, rows):
    """Fibre levels of one wavelength-calibrated science extraction, by channel.

    ``extraction`` is ``{'extractions': [...], 'metadata': [...]}`` (``correct_wavelengths``);
    each object has live-indexed ``counts``, ``wave``, ``dq`` and ``dead_fibers``. Rows are
    mapped to physical fibre ids (``live_fibre_ids``) and divided by their twilight flat from
    ``rows`` (:func:`load_corrections`). Returns ``{channel: (level, noise)}`` aligned to
    ``keys[channel]``.
    """
    by_chan = {}
    for obj, meta in zip(extraction['extractions'], extraction['metadata']):
        c = str(meta.get('channel', '')).strip().lower()
        if c not in keys or getattr(obj, 'counts', None) is None:
            continue
        counts = np.asarray(obj.counts, dtype=float)
        wave = getattr(obj, 'wave', None)
        if wave is None or np.shape(wave) != counts.shape:
            continue
        wave = np.asarray(wave, dtype=float)
        dq = getattr(obj, 'dq', None)
        mask = (np.asarray(dq) != 0) if dq is not None and np.shape(dq) == counts.shape \
            else np.zeros(counts.shape, dtype=bool)
        bs = f"{str(meta.get('bench', '')).strip()}{str(meta.get('side', '')).strip().upper()}"
        fids = live_fibre_ids(counts.shape[0], getattr(obj, 'dead_fibers', None) or [])
        corr = np.array([_correction_row(rows, (c, bs, fid), wave[j])
                         for j, fid in enumerate(fids)]).reshape(counts.shape)
        d = by_chan.setdefault(c, {'counts': [], 'wave': [], 'mask': [], 'corr': [], 'key': []})
        d['counts'].append(counts)
        d['wave'].append(wave)
        d['mask'].append(mask)
        d['corr'].append(corr)
        d['key'] += [(bs, fid) for fid in fids]
    out = {}
    for c, d in by_chan.items():
        widths = {a.shape[1] for a in d['counts']}
        if len(widths) != 1:
            logger.warning(f"superflat: {c} cameras differ in width {sorted(widths)}; skipped")
            continue
        level, noise = fibre_levels(np.vstack(d['counts']), np.vstack(d['wave']),
                                    np.vstack(d['mask']), np.vstack(d['corr']), c)
        pos = {(str(b), int(f)): j for j, (b, f) in enumerate(zip(*keys[c]))}
        lv = np.full(len(keys[c][0]), np.nan)
        ns = np.full(len(keys[c][0]), np.nan)
        for j, k in enumerate(d['key']):
            if k in pos:
                lv[pos[k]], ns[pos[k]] = level[j], noise[j]
        out[c] = (lv, ns)
    return out


def write_scale_file(path, tables, source, frames=(), fields=(), field_pointings=(),
                     reason=None, twilight_file=None):
    """Write ``superflat_scale.fits``: one table per channel (:data:`SCALE_COLUMNS`).

    The primary header records the source (``SFLAT``: run/none), the frames and their fields,
    the field pointings, the constants and FFVER. The file is the record of this run's
    superflat (e.g. to compare nights); it is not read back by the pipeline.
    """
    primary = fits.PrimaryHDU()
    h = primary.header
    h['DATE'] = (datetime.now().isoformat(), 'File creation date')
    h['SFLAT'] = (source, 'night-sky superflat source (run/none)')
    h['SFLATN'] = (len(frames), 'science frames in the superflat')
    h['SFLATNF'] = (len(set(fields)), 'fields (pointings) among them')
    if reason:
        h['SFLATWHY'] = (str(reason)[:68], 'why there is no run superflat')
    if twilight_file:
        h['TWICORR'] = (os.path.basename(twilight_file), 'twilight-only fibre flat it scales')
    h['FFVER'] = (FFVER, 'fibre-flat version')
    stamp_recipe(h, 'science')
    h['SFOBJSIG'] = (OBJ_NSIG, 'object seed threshold, robust sigma')
    h['SFGROW'] = (GROW, 'object mask growth, fibre spacings')
    h['SFTOL'] = (TOL, 'cross-field agreement that releases a seed')
    h['SFMINFR'] = (MIN_FRAMES, 'unmasked frames a fibre needs')
    h['SFOHCUT'] = (OH_CUT, 'sky-line threshold above continuum')
    h['SFLINPAD'] = (LINE_PAD, 'sky-line growth, A')
    h['SFFIELDS'] = (FIELD_SEPARATION_ARCSEC, 'field separation, arcsec')
    for c in CHANNELS:
        lo, hi = CLEAN_WINDOWS[c]
        h[f'SFWIN{c[0].upper()}'] = (f'{lo:.0f}-{hi:.0f}', f'{c} clean window, A')
    for i, (name, fld) in enumerate(zip(frames, fields)):
        h[f'SFFR{i + 1:03d}'] = (os.path.basename(str(name))[:60], f'field {fld}')
    for k, p in enumerate(field_pointings):
        if p is not None:
            h[f'SFFLD{k:03d}'] = (f'{p[0]:.5f} {p[1]:+.5f}', f'field {k} RA DEC, deg')
    hdul = fits.HDUList([primary])
    for c in CHANNELS:
        if c not in tables:
            continue
        t = tables[c]
        cols = [fits.Column(name='BENCHSIDE', format='2A', array=np.asarray(t['BENCHSIDE'])),
                fits.Column(name='FIBER_ID', format='J', array=np.asarray(t['FIBER_ID']))]
        for name in ('SCALE', 'SCALE_BENCH', 'SCALE_FIBRE', 'NOISE'):
            cols.append(fits.Column(name=name, format='D', array=np.asarray(t[name], float)))
        cols.append(fits.Column(name='NFRAMES', format='J', array=np.asarray(t['NFRAMES'])))
        for name in ('RELEASED', 'FILLED'):
            cols.append(fits.Column(name=name, format='L', array=np.asarray(t[name], bool)))
        tbl = fits.BinTableHDU.from_columns(cols)
        tbl.header['EXTNAME'] = c.upper()
        tbl.header['CHANNEL'] = c
        tbl.header['NRELEASE'] = (int(np.sum(t['RELEASED'])), 'fibres released by the field test')
        tbl.header['NFILLED'] = (int(np.sum(t['FILLED'])), 'fibres given the bench-side median')
        hdul.append(tbl)
    hdul.writeto(path, overwrite=True)
    logger.info(f"Superflat scale written: {path} (source={source})")
    return path


def read_scale_file(path):
    """``(tables, header)`` of a ``superflat_scale.fits``."""
    tables = {}
    with fits.open(path) as hdul:
        header = hdul[0].header.copy()
        for ext in hdul[1:]:
            c = str(ext.header.get('CHANNEL', ext.header.get('EXTNAME', ''))).strip().lower()
            if c not in CHANNELS:
                continue
            tables[c] = {name: np.asarray(ext.data[name]) for name in SCALE_COLUMNS}
            tables[c]['BENCHSIDE'] = np.char.strip(tables[c]['BENCHSIDE'].astype(str))
    return tables, header


def unit_tables(keys):
    """``s_i = 1`` for every fibre: the twilight flat unchanged."""
    out = {}
    for c, (bs, fid) in keys.items():
        n = len(fid)
        out[c] = {'BENCHSIDE': np.asarray(bs).astype(str), 'FIBER_ID': np.asarray(fid, dtype=int),
                  'SCALE': np.ones(n), 'SCALE_BENCH': np.ones(n), 'SCALE_FIBRE': np.ones(n),
                  'NOISE': np.zeros(n), 'NFRAMES': np.zeros(n, dtype=int),
                  'RELEASED': np.zeros(n, dtype=bool), 'FILLED': np.zeros(n, dtype=bool)}
    return out


def apply_scale(twilight_file, tables, output_file, cards):
    """Write ``output_file`` = the twilight flat ``C_i`` times ``s_i`` from ``tables``.

    A fibre missing from ``tables`` takes the median scale of its bench side there (1 if
    none). ``CORRECTION_VAR`` scales by ``s_i^2``. ``cards`` go to the primary header (with
    FFVER). Each benchside extension records its median scale (``SFBENCH``) and the scatter
    of the fibre part (``SFRMS``, %).
    """
    lookup, bench_med = {}, {}
    for c, t in tables.items():
        bs = np.char.strip(np.asarray(t['BENCHSIDE']).astype(str))
        for b, f, s in zip(bs, t['FIBER_ID'], t['SCALE']):
            lookup[(c, b, int(f))] = float(s)
        for b in np.unique(bs):
            bench_med[(c, b)] = float(np.median(np.asarray(t['SCALE'], float)[bs == b]))
    with fits.open(twilight_file, memmap=False) as hdul:
        for ext in hdul[1:]:
            if ext.header.get('EXTNAME', '').endswith('_REF') or 'CHANNEL' not in ext.header:
                continue
            c = str(ext.header['CHANNEL']).strip().lower()
            b = f"{str(ext.header['BENCH']).strip()}{str(ext.header['SIDE']).strip()}"
            s = np.array([lookup.get((c, b, int(f)), bench_med.get((c, b), 1.0))
                          for f in ext.data['FIBER_ID']], dtype=float)
            ext.data['CORRECTION'] = np.clip(ext.data['CORRECTION'] * s[:, None],
                                             CORRECTION_CLAMP[0], CORRECTION_CLAMP[1])
            if 'CORRECTION_VAR' in ext.data.names:
                ext.data['CORRECTION_VAR'] = ext.data['CORRECTION_VAR'] * (s ** 2)[:, None]
            med = float(np.median(s)) if s.size else 1.0
            ext.header['SFBENCH'] = (round(med, 5), 'median superflat scale s_i')
            ext.header['SFRMS'] = (round(1.4826 * float(np.median(np.abs(s / med - 1))) * 100, 3)
                                   if s.size else 0.0, 'robust scatter of s_i / median, %')
        hdul[0].header['FFVER'] = (FFVER, 'fibre-flat version')
        for k, v in cards.items():
            hdul[0].header[k] = v
        hdul[0].header['HISTORY'] = (f"night-sky superflat applied ({cards.get('SFLAT')}); "
                                     f"twilight-only flat: {os.path.basename(twilight_file)}")
        hdul.writeto(output_file, overwrite=True)
    return output_file


# ──────────────────────────────────────────────────────────────────────────────
# Run-level stage
# ──────────────────────────────────────────────────────────────────────────────

def superflat_settings(config):
    """``(mode, min_exptime)`` from the config; ValueError on a bad value."""
    mode = str(config.get('superflat', 'auto')).strip().lower()
    if mode in ('true', 'on', 'yes'):
        mode = 'auto'
    if mode in ('false', 'no', 'none'):
        mode = 'off'
    if mode not in SUPERFLAT_MODES:
        raise ValueError(f"superflat = {config.get('superflat')!r}: use one of {SUPERFLAT_MODES}")
    try:
        min_exptime = float(config.get('superflat_min_exptime', MIN_EXPTIME))
    except (TypeError, ValueError):
        raise ValueError(f"superflat_min_exptime = {config.get('superflat_min_exptime')!r} "
                         f"is not a number") from None
    if not min_exptime >= 0:
        raise ValueError(f"superflat_min_exptime must be >= 0, got {min_exptime}")
    return mode, min_exptime


def superflat_state(corrections_file):
    """The ``SFLAT`` card of a corrections file (None when the superflat stage has not run)."""
    if not (corrections_file and os.path.exists(corrections_file)):
        return None
    value = fits.getheader(corrections_file, 0).get('SFLAT')
    return None if value is None else str(value).strip()


def preserve_twilight(corrections_file):
    """Path of the twilight-only flat, copying ``corrections_file`` there when it is one.

    A corrections file without ``SFLAT`` is the twilight flat itself: it is copied to
    ``*_twilight.fits`` (overwriting an older copy, which a rebuilt twilight flat supersedes).
    One with ``SFLAT`` already holds ``C_i * s_i``: its twilight copy must exist.
    """
    twi = twilight_corrections_path(corrections_file)
    if superflat_state(corrections_file) is None:
        shutil.copyfile(corrections_file, twi)
    elif not os.path.exists(twi):
        raise FileNotFoundError(f"{os.path.basename(corrections_file)} already holds a superflat "
                                f"but {os.path.basename(twi)} is missing; re-run with clobber = true")
    return twi


def finalise_corrections(corrections_file, tables=None, source='none', frames=(), fields=(),
                         field_pointings=(), reason=None):
    """Write ``superflat_scale.fits`` and ``corrections_file`` = twilight flat x ``s_i``.

    ``tables=None`` means ``s_i = 1`` (``source`` 'none'). Always works from the twilight-only
    copy (:func:`preserve_twilight`), so calling it again gives the same file. Returns the
    scale file's path.
    """
    if source not in SFLAT_SOURCES:
        raise ValueError(f"superflat source must be one of {SFLAT_SOURCES}, not {source!r}")
    twi = preserve_twilight(corrections_file)
    check_recipe(fits.getheader(twi, 0),
                 'lamp_flat' if fits.getheader(twi, 0).get('METHOD') == 'lamp_only'
                 else 'twilight', what=os.path.basename(twi))
    if tables is None:
        tables = unit_tables(load_corrections(twi)[0])
    scale_path = os.path.join(os.path.dirname(os.path.abspath(corrections_file)), SCALE_FILE)
    write_scale_file(scale_path, tables, source, frames=frames, fields=fields,
                     field_pointings=field_pointings, reason=reason, twilight_file=twi)
    cards = {'SFLAT': (source, 'night-sky superflat source (run/none)'),
             'SFLATN': (len(frames), 'science frames in the superflat'),
             'SFLATNF': (len(set(fields)), 'fields (pointings) among them'),
             'SFLATFIL': (SCALE_FILE, 'superflat scale s_i (per fibre)')}
    if reason:
        cards['SFLATWHY'] = (str(reason)[:68], 'why there is no run superflat')
    apply_scale(twi, tables, corrections_file, cards)
    return scale_path


def run_superflat_stage(corrections_file, frames, config):
    """Build the night-sky superflat and put it into ``corrections_file``.

    ``frames``: one dict per science frame with ``name``, ``exptime`` (s), ``pointing``
    (``(ra, dec)`` deg or None) and ``load``, a callable returning its wavelength-calibrated
    extraction (only called for eligible frames, one at a time; the spectra are dropped once
    measured). Eligible: exposure >= ``superflat_min_exptime``. Built from the run when at
    least :data:`MIN_BUILD_FRAMES` eligible frames lie in at least :data:`MIN_BUILD_FIELDS`
    fields; otherwise ``s_i = 1`` (``SFLAT = 'none'``), as with ``superflat = off``. The
    superflat is never carried between runs. Returns an info dict (``source``, ``reason``,
    ``n_frames``, ``n_fields``, ``scale_file``, ``tables``).
    """
    mode, min_exptime = superflat_settings(config)
    info = {'source': 'none', 'reason': None, 'n_frames': 0, 'n_fields': 0, 'tables': None}
    twi = preserve_twilight(corrections_file)
    method = fits.getheader(twi, 0).get('METHOD')
    if mode == 'off':
        info['reason'] = 'superflat = off'
    elif method != 'twilight':
        info['reason'] = f'fibre flat method {method}, not twilight'
    else:
        eligible = [f for f in frames if (f.get('exptime') or 0) >= min_exptime]
        fields = group_fields([f.get('pointing') for f in eligible])
        n_fields = len(set(fields))
        if len(eligible) >= MIN_BUILD_FRAMES and n_fields >= MIN_BUILD_FIELDS:
            keys, rows = load_corrections(twi)
            levels, used, used_fields = [], [], []
            for f, fld in zip(eligible, fields):
                try:
                    ext = f['load']()
                    levels.append(measure_extraction(ext, keys, rows))
                    used.append(f)
                    used_fields.append(fld)
                except Exception as exc:                            # noqa: BLE001
                    logger.warning(f"superflat: could not measure {f.get('name')}: {exc}")
                finally:
                    ext = None
            if len(used) >= MIN_BUILD_FRAMES and len(set(used_fields)) >= MIN_BUILD_FIELDS:
                tables, _ = build_superflat(keys, levels, used_fields)
                ufields = sorted(set(used_fields))
                pts = [next((u.get('pointing') for u, k in zip(used, used_fields) if k == fl),
                            None) for fl in ufields]
                remap = {fl: j for j, fl in enumerate(ufields)}
                info.update(source='run', n_frames=len(used), n_fields=len(ufields),
                            tables=tables)
                info['scale_file'] = finalise_corrections(
                    corrections_file, tables, 'run', frames=[u['name'] for u in used],
                    fields=[remap[k] for k in used_fields], field_pointings=pts)
                return info
            info['reason'] = (f"{len(used)} frame(s) measured in {len(set(used_fields))} field(s)"
                              f"; need {MIN_BUILD_FRAMES} in {MIN_BUILD_FIELDS}")
        else:
            info['reason'] = (f"{len(eligible)} frame(s) >= {min_exptime:g} s in {n_fields} "
                              f"field(s); need {MIN_BUILD_FRAMES} in {MIN_BUILD_FIELDS}")
    info['scale_file'] = finalise_corrections(corrections_file, None, 'none',
                                              reason=info['reason'])
    return info
