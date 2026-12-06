"""
llamas_pyjamas.Arc.slimReference
================================
Slim reference arcs: the few-MB, git-friendly replacement for the 4.8 GB
``LUT/LLAMAS_reference_arc.pkl``.

The pipeline reads only a handful of things from a reference arc (see the
2026-12-05 attribute audit): per fibre ``xshift`` and ``wave`` (copied onto
science extractions by arcTransfer), ``relative_throughput``, the trace y at the
centre column (slit coordinate of the 2D refinement), arc ``counts`` at fibre
150 and the epoch-bootstrap anchor fibres, and channel / bench / side / nfibers,
with the 24 cameras in ``constants.idx_lookup`` order. A slim reference stores
exactly that, as plain arrays in one FITS file:

PRIMARY    provenance keywords (SLIMVER, REFID, VALIDFRM, VALIDTO, FRAMEID, ...)
CAMERAS    table, one row per camera in idx_lookup order: CHANNEL BENCH SIDE NFIBERS
           WAVESRC (epoch | night_arc | reverted | reference | skipped) ARCFILE
           (the night arc a refined camera used); primary ARCDATE / NNIGHTAR
FRAME      per channel, the xshift FRAME: rows (xshift, wave) of fibre 150 of the
           channel's reference camera in the epoch that defined the frame. The
           xshift->wavelength map ``wv_fit`` is refit from these exactly as
           arcSurface/arcLlamas do. Every epoch carries the same frame (the
           2026-07-10 reference); a camera swap never redefines it.
KNOTX      pixel positions of the xshift knots
XSHIFT     (ncam, nfib_max, nknots) xshift sampled at KNOTX; reconstructed per
           fibre with a not-a-knot cubic spline (exact for the shiftArcX
           quadratics; fibre-to-fibre jumps are kept because fibres are
           independent). NaN for absent fibres.
THRUPUT    (ncam, nfib_max) relative_throughput
TRACEY     (ncam, nfib_max) trace y at the centre column
ANCHIDX    (ncam, nanchor) fibre index of each stored arc spectrum, -1 = none
ANCHORS    (ncam, nanchor, naxis1) arc counts at those fibres (float32)

``wave`` is not stored: it is ``wv_fit(xshift)`` (verified exact on the
2026-07-10 reference).

Anchors are fibre 150 plus the nine ``arcSurface._bootstrap_multi`` targets,
each moved to the first fibre in the same 0, +1, -1, +2, -2 order that has
signal, so the bootstrap finds the stored spectrum first. Counts of other
fibres are zero: with a night arc nothing reads them; without one the 2D
refinement detects no lines and leaves the epoch solution in place.

Usage:
    build_slim(arcdict_or_path, out_path, refid=..., valid_from=..., valid_to=...)
    d = load_slim(path)      # {'extractions', 'metadata', 'primary_header', 'frame'}
    report = compare(arcdict, d)
"""

import os
import re
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
from astropy.io import fits
from scipy.interpolate import CubicSpline

from llamas_pyjamas.constants import idx_lookup
from pypeit.core.fitting import robust_fit

SLIM_VERSION = 1
REF_FIBER = 150
REF_CAMERA = {'red': ('red', '4', 'A'), 'green': ('green', '4', 'A'), 'blue': ('blue', '4', 'A')}
N_ANCHORS = 9
KNOT_STEP = 32
CAMERA_ORDER = sorted(idx_lookup, key=idx_lookup.get)   # [(channel, bench, side), ...]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def wv_fit_from_frame(frame_xshift, frame_wave):
    """The xshift->wavelength map, built exactly as arcSurface.refineArcX2D does."""
    s = np.argsort(frame_xshift)
    return robust_fit(frame_xshift[s], frame_wave[s], function='legendre', order=5,
                      lower=3, upper=3, maxdev=5)


def knot_positions(naxis1, step=KNOT_STEP):
    k = np.arange(0, naxis1, step, dtype=float)
    if k[-1] != naxis1 - 1:
        k = np.append(k, naxis1 - 1.0)
    return k


def anchor_fibres(counts, nfibers, n_anchors=N_ANCHORS):
    """Fibre 150 plus the _bootstrap_multi targets, moved onto fibres with signal."""
    def live(f):
        return 0 <= f < nfibers and np.nanstd(np.nan_to_num(counts[f])) > 0

    chosen = []
    targets = [min(REF_FIBER, nfibers - 1)]
    lo, hi = 5, nfibers - 6
    if hi - lo >= 2 * n_anchors:
        targets += list(np.linspace(lo, hi, n_anchors).round().astype(int))
    for t in targets:
        for d in (0, 1, -1, 2, -2):
            if live(t + d) and (t + d) not in chosen:
                chosen.append(int(t + d))
                break
    return chosen


def is_slim(path):
    """True for a slim reference file (FITS), False for an extraction pickle."""
    return isinstance(path, str) and path.lower().endswith(('.fits', '.fits.gz', '.fit'))


def load_arc(arc):
    """Load an arc solution from any of the forms the pipeline passes around.

    An already-loaded arcdict is returned as is; a slim reference (FITS) goes
    through load_slim; anything else is an extraction pickle
    (ExtractLlamas.loadExtraction), so existing pickle paths behave exactly as
    before.
    """
    if isinstance(arc, dict):
        return arc
    if is_slim(arc):
        return load_slim(arc)
    from llamas_pyjamas.Extract.extractLlamas import ExtractLlamas
    return ExtractLlamas.loadExtraction(arc)


_as_arcdict = load_arc


def _camera_index(metadata):
    """Map (channel, bench, side) -> position in the input arcdict."""
    return {(m['channel'], str(m['bench']), m['side']): i for i, m in enumerate(metadata)}


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def arc_date(filename):
    """UT date 'YYYY-MM-DD' from a LLAMAS frame name (LLAMAS_2026-09-30_18-17-21.6_...), or ''."""
    m = re.search(r'(\d{4}-\d{2}-\d{2})', os.path.basename(str(filename or '')))
    return m.group(1) if m else ''


def build_slim(arc, out_path, refid, valid_from=None, valid_to=None, frame_from=None,
               source=None, knot_step=KNOT_STEP, overwrite=False, frame=None, wavesrc=None):
    """Write a slim reference from a full arcdict (or the path of an arc pickle).

    Args:
        arc: arcdict ({'extractions', 'metadata'}) or path to an extraction pickle
            whose xshift/wave hold the epoch's solution.
        out_path: FITS file to write.
        refid: identifier, e.g. 'refarc_2026-09-23' (matches the register entry).
        valid_from, valid_to: 'YYYY-MM-DD' or None (provenance only; the register
            is what the pipeline selects on).
        frame_from: path of an existing slim reference whose FRAME to copy. None =
            define the frame from this arc (fibre 150 of each channel's 4A camera);
            only the first epoch should do that.
        source: free-text provenance (source arc / trace frames).
        knot_step: xshift knot spacing in pixels (1 = every pixel, exact; used
            for per-night refined solutions written to a run's output folder).
        frame: {channel: (xshift, wave)} to use as the FRAME directly (e.g. the
            'frame' of a loaded slim reference); takes precedence over frame_from.
        wavesrc: {(channel, bench, side): (status, night arc file)} from
            refineArcX2D; written as the CAMERAS columns WAVESRC / ARCFILE, with
            the night arc's date as ARCDATE. Default: the arc's own 'wavesrc', else
            'epoch' (an epoch reference, not refined on a night arc).
    Returns:
        out_path
    """
    if os.path.exists(out_path) and not overwrite:
        raise FileExistsError(out_path)
    d = _as_arcdict(arc)
    ext, meta = d['extractions'], d['metadata']
    where = _camera_index(meta)
    missing = [c for c in CAMERA_ORDER if c not in where]
    if missing:
        raise ValueError(f"arc is missing cameras {missing}")

    naxis1 = ext[0].xshift.shape[1]
    x = np.arange(naxis1, dtype=float)
    kx = knot_positions(naxis1, knot_step)
    kidx = kx.astype(int)
    ncam = len(CAMERA_ORDER)
    nfmax = max(int(m['nfibers']) for m in meta)

    xs_knots = np.full((ncam, nfmax, kx.size), np.nan)
    thru = np.full((ncam, nfmax), np.nan)
    tracey = np.full((ncam, nfmax), np.nan)
    anch_idx = -np.ones((ncam, N_ANCHORS + 1), dtype=np.int16)
    anch = np.zeros((ncam, N_ANCHORS + 1, naxis1), dtype=np.float32)
    nfib = np.zeros(ncam, dtype=np.int16)

    for c, cam in enumerate(CAMERA_ORDER):
        e = ext[where[cam]]
        n = int(meta[where[cam]]['nfibers'])
        nfib[c] = n
        xs = np.asarray(e.xshift, dtype=float)[:n]
        xs_knots[c, :n] = xs[:, kidx]
        rt = getattr(e, 'relative_throughput', None)
        if rt is not None:
            thru[c, :n] = np.asarray(rt, dtype=float)[:n]
        try:
            tr = np.asarray(e.trace.traces, dtype=float)
            tracey[c, :n] = tr[:n, tr.shape[1] // 2]
        except Exception:
            pass
        counts = np.asarray(e.counts, dtype=float)
        for k, f in enumerate(anchor_fibres(counts, n)):
            anch_idx[c, k] = f
            anch[c, k] = np.nan_to_num(counts[f]).astype(np.float32)

    # The xshift frame
    if frame is not None:
        frame = {ch: (np.asarray(frame[ch][0], float), np.asarray(frame[ch][1], float))
                 for ch in REF_CAMERA}
        frame_id = (d.get('primary_header') or {}).get('FRAMEID', refid)
    elif frame_from is None:
        frame = {}
        for ch, cam in REF_CAMERA.items():
            e = ext[where[cam]]
            frame[ch] = (np.asarray(e.xshift[REF_FIBER], dtype=float),
                         np.asarray(e.wave[REF_FIBER], dtype=float))
        frame_id = refid
    else:
        with fits.open(frame_from) as h:
            fr = h['FRAME'].data
            frame = {ch: (np.asarray(fr[f'XSHIFT_{ch.upper()}'], float),
                          np.asarray(fr[f'WAVE_{ch.upper()}'], float)) for ch in REF_CAMERA}
            frame_id = h[0].header['FRAMEID']

    ph = fits.Header()
    ph['SLIMVER'] = (SLIM_VERSION, 'slimReference format version')
    ph['REFID'] = (refid, 'register id of this reference arc')
    ph['VALIDFRM'] = (valid_from or '', 'first valid UT date (inclusive)')
    ph['VALIDTO'] = (valid_to or '', 'last valid UT date (exclusive)')
    ph['FRAMEID'] = (frame_id, 'reference that defines the xshift frame')
    ph['REFFIBER'] = (REF_FIBER, 'frame fibre in each channel 4A camera')
    ph['KNOTSTEP'] = (knot_step, 'xshift knot spacing [px]')
    ph['NPIXDISP'] = (naxis1, 'detector columns along dispersion')
    ph['NANCHOR'] = (N_ANCHORS, 'bootstrap anchor fibres (plus fibre 150)')
    ph['BUILT'] = (datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S'), 'UTC')
    src_files = sorted({os.path.basename(str(getattr(e, 'fitsfile', '') or '')) for e in ext} - {''})
    for i, s in enumerate(src_files[:5]):
        ph[f'SRCFIL{i}'] = s[:68]
    if source:
        ph.add_history(f'source: {source}')

    ws = wavesrc if wavesrc is not None else (d.get('wavesrc') or {})
    src = [ws.get(c, ('epoch', '')) for c in CAMERA_ORDER]
    night_files = sorted({f for st, f in src if st == 'night_arc' and f})
    dates = sorted({arc_date(f) for f in night_files} - {''})
    ph['ARCDATE'] = (dates[0] if len(dates) == 1 else ','.join(dates)[:68],
                     'UT date of the night arc(s); empty = epoch only')
    ph['NNIGHTAR'] = (sum(st == 'night_arc' for st, _ in src),
                      'cameras refined on a night arc')

    cams = fits.BinTableHDU.from_columns([
        fits.Column(name='CHANNEL', format='5A', array=[c[0] for c in CAMERA_ORDER]),
        fits.Column(name='BENCH', format='1A', array=[c[1] for c in CAMERA_ORDER]),
        fits.Column(name='SIDE', format='1A', array=[c[2] for c in CAMERA_ORDER]),
        fits.Column(name='NFIBERS', format='I', array=nfib),
        fits.Column(name='WAVESRC', format='12A', array=[s[0] for s in src]),
        fits.Column(name='ARCFILE', format='64A', array=[s[1][:64] for s in src])],
        name='CAMERAS')
    frame_cols = []
    for ch in REF_CAMERA:
        frame_cols += [fits.Column(name=f'XSHIFT_{ch.upper()}', format='D', array=frame[ch][0]),
                       fits.Column(name=f'WAVE_{ch.upper()}', format='D', array=frame[ch][1])]
    hdul = fits.HDUList([
        fits.PrimaryHDU(header=ph), cams,
        fits.BinTableHDU.from_columns(frame_cols, name='FRAME'),
        fits.ImageHDU(kx, name='KNOTX'),
        fits.ImageHDU(xs_knots, name='XSHIFT'),
        fits.ImageHDU(thru, name='THRUPUT'),
        fits.ImageHDU(tracey, name='TRACEY'),
        fits.ImageHDU(anch_idx, name='ANCHIDX'),
        fits.ImageHDU(anch, name='ANCHORS')])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    hdul.writeto(out_path, overwrite=overwrite)
    return out_path


# ---------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------

class SlimArcCamera:
    """Stand-in for one ExtractLlamas arc object, carrying only what the pipeline reads."""

    def __init__(self, channel, bench, side, nfibers, xshift, wave, relative_throughput,
                 counts, tracey):
        self.channel = channel
        self.bench = int(bench)
        self.side = side
        self.xshift = xshift
        self.wave = wave
        self.relative_throughput = relative_throughput
        self.counts = counts
        self.trace = SimpleNamespace(traces=tracey[:, None].copy(), nfibers=int(nfibers))
        self.dead_fibers = []
        self.fitsfile = ''


def load_slim(path):
    """Read a slim reference into the arcdict structure the pipeline expects.

    Returns {'extractions': [24 SlimArcCamera in idx_lookup order], 'metadata': [...],
    'primary_header': Header, 'frame': {channel: (xshift, wave)}}. Arrays are
    writable float64 (refineArcX2D updates xshift/wave in place).
    """
    with fits.open(path) as h:
        ph = h[0].header.copy()
        if int(ph.get('SLIMVER', 0)) != SLIM_VERSION:
            raise ValueError(f"{path}: SLIMVER {ph.get('SLIMVER')} != {SLIM_VERSION}")
        cams = h['CAMERAS'].data
        fr = h['FRAME'].data
        kx = np.asarray(h['KNOTX'].data, dtype=float)
        xs_knots = np.asarray(h['XSHIFT'].data, dtype=float)
        thru = np.asarray(h['THRUPUT'].data, dtype=float)
        tracey = np.asarray(h['TRACEY'].data, dtype=float)
        anch_idx = np.asarray(h['ANCHIDX'].data, dtype=int)
        anch = np.asarray(h['ANCHORS'].data, dtype=float)

    naxis1 = int(ph['NPIXDISP'])
    x = np.arange(naxis1, dtype=float)
    frame = {ch: (np.asarray(fr[f'XSHIFT_{ch.upper()}'], float),
                  np.asarray(fr[f'WAVE_{ch.upper()}'], float)) for ch in REF_CAMERA}
    wv = {ch: wv_fit_from_frame(*frame[ch]) for ch in REF_CAMERA}

    names = cams.columns.names
    extractions, metadata, wavesrc = [], [], {}
    for c in range(len(cams)):
        ch = str(cams['CHANNEL'][c]).strip()
        bench = str(cams['BENCH'][c]).strip()
        side = str(cams['SIDE'][c]).strip()
        n = int(cams['NFIBERS'][c])
        k = xs_knots[c, :n]
        good = np.all(np.isfinite(k), axis=1)
        xshift = np.full((n, naxis1), np.nan)
        if good.any():
            xshift[good] = CubicSpline(kx, k[good].T, bc_type='not-a-knot')(x).T
        wave = np.full_like(xshift, np.nan)
        if good.any():
            wave[good] = wv[ch].eval(xshift[good].ravel()).reshape(int(good.sum()), naxis1)
        counts = np.zeros((n, naxis1))
        for j, f in enumerate(anch_idx[c]):
            if 0 <= f < n:
                counts[f] = anch[c, j]
        extractions.append(SlimArcCamera(ch, bench, side, n, xshift, wave,
                                         np.nan_to_num(thru[c, :n], nan=0.0), counts,
                                         tracey[c, :n]))
        metadata.append({'channel': ch, 'bench': int(bench), 'side': side, 'nfibers': n})
        if 'WAVESRC' in names:
            wavesrc[(ch, bench, side)] = (str(cams['WAVESRC'][c]).strip(),
                                          str(cams['ARCFILE'][c]).strip())
    return {'extractions': extractions, 'metadata': metadata, 'primary_header': ph,
            'frame': frame, 'slim': True, 'wavesrc': wavesrc}


# ---------------------------------------------------------------------------
# verification
# ---------------------------------------------------------------------------

def compare(full, slim):
    """Per camera, how well a slim reference reproduces the full one.

    Returns a list of dicts: camera, nfibers, max |dxshift| px, max |dwave| A,
    max |dthroughput|, max |dtracey| px, anchors stored, anchor counts exact.
    """
    full = _as_arcdict(full)
    slim = _as_arcdict(slim) if not isinstance(slim, dict) else slim
    wf, ws = _camera_index(full['metadata']), _camera_index(slim['metadata'])
    rows = []
    for cam in CAMERA_ORDER:
        a, b = full['extractions'][wf[cam]], slim['extractions'][ws[cam]]
        n = b.xshift.shape[0]
        dxs = np.nanmax(np.abs(np.asarray(a.xshift, float)[:n] - b.xshift))
        dwv = np.nanmax(np.abs(np.asarray(a.wave, float)[:n] - b.wave))
        rt = np.asarray(getattr(a, 'relative_throughput', np.zeros(n)), float)[:n]
        dtp = np.nanmax(np.abs(np.nan_to_num(rt) - b.relative_throughput))
        try:
            tr = np.asarray(a.trace.traces, float)
            dty = np.nanmax(np.abs(tr[:n, tr.shape[1] // 2] - b.trace.traces[:, 0]))
        except Exception:
            dty = np.nan
        stored = np.where(np.any(b.counts != 0, axis=1))[0]
        cnt_ok = all(np.allclose(np.nan_to_num(np.asarray(a.counts, float)[f]),
                                 b.counts[f], rtol=1e-6, atol=1e-3) for f in stored)
        rows.append({'camera': f"{cam[1]}{cam[2]} {cam[0]}", 'nfibers': n,
                     'dxshift_px': float(dxs), 'dwave_A': float(dwv), 'dthru': float(dtp),
                     'dtracey_px': float(dty), 'anchors': [int(f) for f in stored],
                     'counts_exact': bool(cnt_ok),
                     'thru_min': float(np.nanmin(rt)) if rt.size else np.nan,
                     'thru_max': float(np.nanmax(rt)) if rt.size else np.nan})
    return rows
