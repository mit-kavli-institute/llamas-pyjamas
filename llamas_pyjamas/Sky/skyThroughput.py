"""
Per-fibre, wavelength-dependent throughput for the base sky model.

``skyModel_1d`` fits one b-spline sky per camera and scales it to each fibre. With a scalar
throughput per fibre it cannot follow throughput that changes SHAPE with wavelength from
fibre to fibre. The dichroic edges do exactly that: their wavelength moves with the angle
of incidence, so at the blue 4550/4670 A edges the fibre-flat correction is ~0.3 at the
slit ends and ~1.7 mid-slit. The model then over-subtracts the slit ends and
under-subtracts the middle there, and the fibre flat (applied afterwards) amplifies the
residual where the correction is small.

The fix is to scale the model to each fibre by a throughput VECTOR: the wavelength shape of
its fibre-flat correction C_f(lambda) (from ``fibre_flat_corrections.fits``, normalised to
its median over the central columns) times its scalar twilight throughput (x the camera
scale k below). The sky is fitted to counts / vector and subtracted as B x vector. Using
C_f whole would also fix the edges, but C_f's per-fibre level carries the lamp's
illumination pattern (~4% fibre to fibre in blue), which doubled the scatter of the sky
fibres' levels on 2026-10-01; the twilight throughput sets the level better.

C_f is a lamp-shape x twilight-throughput product that should change little from night to
night, so it is checked before use and replaced by the scalar throughput where it looks
wrong:

* per fibre: too many non-finite or non-positive samples in the central columns, a median
  outside ``FIBRE_MEDIAN_RANGE``, or a median C/tp far from the camera's;
* per camera: too many bad fibres, a camera scale C/tp outside ``CAMERA_K_RANGE``, a
  column count that does not match the extraction, or (with a reference corrections file
  from another night) a fibre-normalised shape that differs from the reference by more
  than ``REF_MAX_SHAPE_DEV``.

A fallback fibre uses its scalar throughput times the camera's median C/tp (``k``), so its
fitted points sit on the same scale as the vector fibres (C is normalised across the IFU,
the scalar throughput per camera).

Public API
----------
load_corrections(path) -> {(channel, bench, side): (fibre_ids, C)}
attach_throughput_vectors(extractions, metadata, corrections, reference=None) -> report
fibre_throughput(extraction, row) -> scalar or (n_columns,) array
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)

CENTRAL = (0.10, 0.90)            # fraction of columns used for the checks
FIBRE_MAX_BAD_FRAC = 0.05         # non-finite / <= MIN_C samples allowed in the central columns
MIN_C = 0.02                      # below this a sample is unusable (beyond the dichroic cut)
FIBRE_MEDIAN_RANGE = (0.2, 5.0)   # a fibre's median C over the central columns
FIBRE_RATIO_DEV = 0.25            # |(C/tp) / k - 1| allowed for a fibre
CAMERA_MAX_BAD_FRAC = 0.20        # more bad fibres than this: the whole camera falls back
CAMERA_K_RANGE = (0.5, 2.0)       # camera median C/tp
REF_MAX_SHAPE_DEV = 0.10          # median |shape / reference shape - 1| allowed


def _key(channel, bench, side):
    return (str(channel).lower(), str(bench), str(side).upper())


def load_corrections(path):
    """``{(channel, bench, side): (fibre_ids, C)}`` from a ``fibre_flat_corrections.fits``.

    Fibre ids are physical (the file records ``FIBIDS = physical``); returns ``{}`` for a
    file that labels fibres by extraction row, which would misplace C above a dead fibre.
    """
    from astropy.io import fits
    out = {}
    with fits.open(path) as h:
        if h[0].header.get('FIBIDS') != 'physical':
            logger.warning("skyThroughput: %s does not label fibres by physical id; "
                           "vector throughput disabled", path)
            return out
        for e in h[1:]:
            name = e.header.get('EXTNAME', '')
            if name.endswith('_REF') or e.data is None:
                continue
            try:
                ch, bench, side = name.lower().split('_')
            except ValueError:
                continue
            out[_key(ch, bench, side)] = (np.asarray(e.data['FIBER_ID']).astype(int),
                                          np.asarray(e.data['CORRECTION'], dtype=float))
    return out


def _central(nx):
    return slice(int(CENTRAL[0] * nx), int(CENTRAL[1] * nx))


def _row_for(fids, fid):
    m = np.where(fids == fid)[0]
    return int(m[0]) if m.size else None


def check_camera(C_rows, tp, reference_rows=None):
    """Validate one camera's corrections, rows already matched to the extraction's fibres.

    Parameters
    ----------
    C_rows : (n, nx) array, NaN rows for fibres with no correction
    tp : (n,) scalar throughputs
    reference_rows : (n, nx) array or None, the same fibres from another night

    Returns
    -------
    dict with ``fibre_ok`` (n,) bool, ``k`` (camera median C/tp), ``camera_ok`` bool,
    ``reasons`` (list of str) and ``n_bad``.
    """
    n, nx = C_rows.shape
    cen = _central(nx)
    c = C_rows[:, cen]
    tp = np.where(np.isfinite(tp) & (tp > 0), tp, np.nan)
    with np.errstate(all='ignore'):
        bad_frac = np.mean(~(np.isfinite(c) & (c > MIN_C)), axis=1)
        med = np.nanmedian(np.where(c > MIN_C, c, np.nan), axis=1)
        ratio = med / tp
    ok = ((bad_frac <= FIBRE_MAX_BAD_FRAC) & np.isfinite(med)
          & (med >= FIBRE_MEDIAN_RANGE[0]) & (med <= FIBRE_MEDIAN_RANGE[1]) & np.isfinite(ratio))
    k = float(np.nanmedian(ratio[ok])) if ok.any() else float('nan')
    if np.isfinite(k):
        ok &= np.abs(ratio / k - 1.0) <= FIBRE_RATIO_DEV
    reasons = []
    n_bad = int(n - ok.sum())
    if n_bad > CAMERA_MAX_BAD_FRAC * n:
        reasons.append(f'{n_bad}/{n} fibres fail the checks')
    if not (np.isfinite(k) and CAMERA_K_RANGE[0] <= k <= CAMERA_K_RANGE[1]):
        reasons.append(f'camera scale C/tp = {k:.3f} outside {CAMERA_K_RANGE}')
    if reference_rows is not None and ok.any():
        r = reference_rows[:, cen]
        with np.errstate(all='ignore'):
            sh = c / np.nanmedian(np.where(c > MIN_C, c, np.nan), axis=1)[:, None]
            rs = r / np.nanmedian(np.where(r > MIN_C, r, np.nan), axis=1)[:, None]
            dev = np.nanmedian(np.abs(sh / rs - 1.0), axis=1)
        dev_cam = float(np.nanmedian(dev[ok])) if np.isfinite(dev[ok]).any() else float('nan')
        if np.isfinite(dev_cam) and dev_cam > REF_MAX_SHAPE_DEV:
            reasons.append(f'shape differs from the reference night by {100 * dev_cam:.1f}% '
                           f'(> {100 * REF_MAX_SHAPE_DEV:.0f}%)')
    return {'fibre_ok': ok, 'k': k, 'camera_ok': not reasons, 'reasons': reasons, 'n_bad': n_bad}


def attach_throughput_vectors(extractions, metadata, corrections, reference=None):
    """Give each extraction object a ``throughput_vector`` (n_fibres, n_columns).

    Rows come from ``corrections`` (see :func:`load_corrections`), matched by physical
    fibre id (extraction rows mapped around the camera's ``dead_fibers``). Fibres failing
    :func:`check_camera` get ``relative_throughput x k`` (constant); a camera that fails
    as a whole keeps ``throughput_vector = None`` and the scalar throughput. Samples with
    C <= MIN_C or non-finite (beyond the dichroic cut) also take the fallback value.

    Returns ``{(channel, bench, side): {'mode', 'n_vector', 'n_fallback', 'k', 'reasons'}}``.
    """
    from llamas_pyjamas.Utils.deadfibers import live_fibre_ids
    report = {}
    for e, m in zip(extractions, metadata):
        key = _key(m['channel'], m['bench'], m['side'])
        e.throughput_vector = None
        counts = getattr(e, 'counts', None)
        if counts is None:
            continue
        n, nx = np.asarray(counts).shape
        tp = np.asarray(getattr(e, 'relative_throughput', np.ones(n)), dtype=float)[:n]
        if key not in corrections:
            report[key] = {'mode': 'scalar', 'n_vector': 0, 'n_fallback': n, 'k': float('nan'),
                           'reasons': ['no fibre-flat correction for this camera']}
            continue
        fids_c, C = corrections[key]
        if C.shape[1] != nx:
            report[key] = {'mode': 'scalar', 'n_vector': 0, 'n_fallback': n, 'k': float('nan'),
                           'reasons': [f'correction has {C.shape[1]} columns, extraction {nx}']}
            logger.warning("skyThroughput: %s %s%s correction has %d columns vs %d in the "
                           "extraction; scalar throughput used", *key, C.shape[1], nx)
            continue
        phys = np.asarray(live_fibre_ids(n, list(getattr(e, 'dead_fibers', []) or [])), dtype=int)
        rows = np.full((n, nx), np.nan)
        ref_rows = None
        if reference is not None and key in reference and reference[key][1].shape[1] == nx:
            ref_rows = np.full((n, nx), np.nan)
        for i in range(n):
            j = _row_for(fids_c, phys[i])
            if j is not None:
                rows[i] = C[j]
            if ref_rows is not None:
                jr = _row_for(reference[key][0], phys[i])
                if jr is not None:
                    ref_rows[i] = reference[key][1][jr]
        chk = check_camera(rows, tp, ref_rows)
        if not chk['camera_ok']:
            report[key] = {'mode': 'scalar', 'n_vector': 0, 'n_fallback': n, 'k': chk['k'],
                           'reasons': chk['reasons']}
            logger.warning("skyThroughput: %s %s%s fibre-flat correction failed the checks "
                           "(%s); the base sky uses the scalar throughput", *key,
                           '; '.join(chk['reasons']))
            continue
        k = chk['k']
        tps = np.where(np.isfinite(tp) & (tp > 0), tp, 1.0)
        fallback = (tps * k)[:, None] * np.ones((1, nx))
        # Shape from C, level from the scalar (twilight) throughput: each row is normalised to
        # its central-column median and scaled by tp x k. C's per-fibre LEVEL carries the lamp's
        # illumination pattern (~4% fibre to fibre in blue on 2026-10-01), which doubled the
        # sky-fibre level scatter when C was used whole; its SHAPE is what the edges need.
        with np.errstate(all='ignore'):
            med = np.nanmedian(np.where(rows > MIN_C, rows, np.nan)[:, _central(nx)], axis=1)
            shaped = rows / med[:, None] * (tps * k)[:, None]
        vec = np.where(chk['fibre_ok'][:, None] & np.isfinite(shaped) & (rows > MIN_C),
                       shaped, fallback)
        e.throughput_vector = vec.astype(np.float32)
        n_fb = int((~chk['fibre_ok']).sum())
        report[key] = {'mode': 'vector', 'n_vector': n - n_fb, 'n_fallback': n_fb, 'k': k,
                       'reasons': []}
        if n_fb:
            logger.info("skyThroughput: %s %s%s %d/%d fibres use the scalar throughput "
                        "(x k=%.3f): their fibre-flat correction failed the checks",
                        *key, n_fb, n, k)
    return report


def fibre_throughput(extraction, row):
    """The throughput the base sky uses for one fibre: its C(lambda) row or its scalar."""
    vec = getattr(extraction, 'throughput_vector', None)
    if vec is not None:
        return vec[row]
    tp = extraction.relative_throughput[row]
    return tp if (np.isfinite(tp) and tp > 0) else 1.0
