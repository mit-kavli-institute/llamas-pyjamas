"""
Differential atmospheric refraction (DAR) in a stack: measure it per exposure and take it out.

Without a working atmospheric dispersion compensator a source walks across the fibres with
wavelength, by a different amount and in a different direction in every exposure of a stack. A
co-add that places each fibre at one sky position for all wavelengths then smears the source, and
its position in a cube drifts from plane to plane.

measure_tracks   per exposure, the centroids of the reference sources in wavelength bins of every
                 channel, fit jointly as  offset = a * dn(lambda) + b_source,  with dn the air
                 refractivity relative to LAM_REF. One track (a_x, a_y) per exposure for
                 3700-9300 A; the shape with wavelength is the physical one, so two numbers
                 describe an exposure.
dar_image        an image with every fibre moved back by its exposure's track at the wavelength
dar_cube         being built. The band is cut into slices of equal refractivity, narrow enough
                 that the largest track moves less than MAX_STEP within a slice; each slice is
                 co-added on the product's own grid and the slices are summed (image) or joined
                 (cube).

The track is zero at LAM_REF = 5700 A, in the green band the astrometric registration is solved
in, so the correction leaves the astrometry of the stack unchanged.
"""

import dataclasses
import logging
from typing import Dict, Optional, Sequence

import numpy as np

from llamas_pyjamas.Combine.spectrum import _refractivity, _subselect

logger = logging.getLogger(__name__)

LAM_REF = 5700.0
#: Per channel: (first wavelength, last wavelength, number of bins) of the centroid measurements.
BINS = {'blue': (3700, 4850, 6), 'green': (4700, 7000, 6), 'red': (6800, 9300, 5)}
R_AP = 3.0                                   #: centroid aperture radius, arcsec
MIN_COVER = 0.9                              #: required fraction of the aperture's fibres with data
FIB_AREA = 0.75 ** 2 * np.sqrt(3) / 2        #: hexagonal cell of the IFU, arcsec^2
MAX_STEP = 0.15                              #: largest track change within one slice, arcsec


def dn(lam):
    """Air refractivity relative to LAM_REF, in units of 1e-6."""
    return (_refractivity(lam) - _refractivity(LAM_REF)) * 1e6


def gauss_centroid(dx, dy, v):
    """Centre (x0, y0) of a circular 2-D Gaussian plus a constant fit to fibre values ``v`` at
    offsets (dx, dy) in arcsec, or None. The data are normalised to order one for the fit."""
    from scipy.optimize import least_squares
    if len(v) < 10 or not np.isfinite(v).all():
        return None
    sc = np.max(v) - np.median(v)
    if not sc > 0:
        return None
    v = v / sc
    pos = np.clip(v, 0, None)
    x0 = float(np.sum(pos * dx) / pos.sum())
    y0 = float(np.sum(pos * dy) / pos.sum())
    p0 = [np.clip(x0, -2.4, 2.4), np.clip(y0, -2.4, 2.4), 1.0, 0.7, float(np.median(v))]
    try:
        r = least_squares(lambda p: p[2] * np.exp(-((dx - p[0]) ** 2 + (dy - p[1]) ** 2) /
                                                  (2 * p[3] ** 2)) + p[4] - v, p0,
                          bounds=([-2.5, -2.5, 0, 0.2, -np.inf], [2.5, 2.5, np.inf, 2.5, np.inf]))
    except Exception:                                    # noqa: BLE001
        return None
    if not r.success or r.x[2] <= 0:
        return None
    return float(r.x[0]), float(r.x[1])


def _radec(sources):
    """[(ra, dec) in deg] from SkyCoords or (ra, dec) pairs."""
    out = []
    for s in sources:
        out.append((float(s.ra.deg), float(s.dec.deg)) if hasattr(s, 'ra')
                   else (float(s[0]), float(s[1])))
    return out


def measure_track(super_rss, sources) -> Optional[dict]:
    """The DAR track of ONE exposure: ``super_rss`` holds that exposure alone, in as many
    channels as there are (at least two are needed). Returns None when it cannot be measured,
    else a dict: ax, ay (arcsec per 1e-6 of refractivity), rms (arcsec), n points used, nrej
    clipped, and the points themselves (d, x, y, src, ch, keep) with the per-source zero points
    (bx, by, srcs)."""
    pts = []                                             # (dn, x, y, source, channel)
    expected = np.pi * R_AP ** 2 / FIB_AREA
    for ch in super_rss.channels:
        if ch not in BINS:
            continue
        lo, hi, nb = BINS[ch]
        edges = np.linspace(lo, hi, nb + 1)
        for s, (ra, dec) in enumerate(_radec(sources)):
            cosd = np.cos(np.radians(dec))
            for i in range(nb):
                ft = super_rss.collapse_band(edges[i], edges[i + 1], channels=[ch])
                if len(ft) == 0:
                    continue
                dx = (ft.ra - ra) * cosd * 3600
                dy = (ft.dec - dec) * 3600
                good = (np.hypot(dx, dy) < R_AP) & np.isfinite(ft.value)
                if good.sum() < MIN_COVER * expected:    # dead or masked fibres bias a centroid
                    continue
                g = gauss_centroid(dx[good], dy[good], ft.value[good])
                if g is not None:
                    pts.append((dn(0.5 * (edges[i] + edges[i + 1])), g[0], g[1], s, ch))
    if len(pts) < 5 or len({p[4] for p in pts}) < 2:
        return None
    d = np.array([p[0] for p in pts])
    x = np.array([p[1] for p in pts])
    y = np.array([p[2] for p in pts])
    src = np.array([p[3] for p in pts])
    srcs = np.unique(src)
    A = np.column_stack([d] + [(src == s).astype(float) for s in srcs])
    keep = np.ones(len(d), bool)
    for _ in range(2):                                   # fit, clip once, refit
        cx = np.linalg.lstsq(A[keep], x[keep], rcond=None)[0]
        cy = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
        res = np.hypot(x - A @ cx, y - A @ cy)
        mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        keep = res < max(3 * mad + np.median(res[keep]), 0.15)
    rms = float(np.sqrt(np.mean(res[keep] ** 2)))
    return dict(ax=float(cx[0]), ay=float(cy[0]), bx=cx[1:], by=cy[1:], srcs=srcs, rms=rms,
                n=int(keep.sum()), nrej=int((~keep).sum()), d=d, x=x, y=y, src=src,
                ch=np.array([p[4] for p in pts]), keep=keep)


def measure_tracks(super_rss, sources: Sequence, *, exclude_cameras=None
                   ) -> Dict[str, Optional[dict]]:
    """{exposure_id: track or None} for every exposure of ``super_rss`` (see
    :func:`measure_track`). ``super_rss`` should hold every channel there is; ``sources`` are
    the reference sources (SkyCoords or (ra, dec) in deg). ``exclude_cameras`` (e.g.
    ``'green:2B'``) leaves cameras out of the centroids without changing ``super_rss``: use it
    for cameras that are kept in the stack but not trusted, such as down-weighted ones."""
    from llamas_pyjamas.Combine.superRSS import parse_cameras
    if super_rss.overrides.get('unreg'):
        raise ValueError('the refraction cannot be measured on unregistered exposures: the '
                         'reference sources are not where the fit looks for them. Register the '
                         'exposures first.')
    out = parse_cameras(exclude_cameras)

    def rows(c, st, k):
        sel = st.exposure == k
        for ch, side in out:
            if ch == c and st.benchside is not None:
                sel = sel & (st.benchside != side)
        return sel

    tracks: Dict[str, Optional[dict]] = {}
    for k, e in enumerate(super_rss.exposures):
        one = dataclasses.replace(super_rss, channels={
            c: _subselect(st, rows(c, st, k)) for c, st in super_rss.channels.items()
            if rows(c, st, k).any()})
        t = measure_track(one, sources)
        tracks[e.exposure_id] = t
        if t is None:
            logger.warning('DAR: %s not measured; this exposure is left uncorrected', e.exposure_id)
            continue
        (bx, by), (rx, ry) = track_offset(t, 3700.0), track_offset(t, 9300.0)
        logger.info('DAR: %s  3700->9300 A %.2f", blue end toward PA %.0f, rms %.2f" (%d bins, '
                    '%d clipped)', e.exposure_id, np.hypot(bx - rx, by - ry),
                    np.degrees(np.arctan2(bx - rx, by - ry)) % 360, t['rms'], t['n'], t['nrej'])
    return tracks


def track_offset(track, lam):
    """(dx, dy) in arcsec (east, north) of the image at wavelength ``lam`` relative to LAM_REF."""
    if track is None:
        return 0.0, 0.0
    return track['ax'] * dn(lam), track['ay'] * dn(lam)


def shifted(super_rss, tracks, lam, channels=None):
    """A copy of ``super_rss`` whose fibres are moved back by their exposure's track at ``lam``."""
    new = dict(super_rss.channels)
    for ch in super_rss._resolve_channels(channels):
        st = super_rss.channels[ch]
        dxs = np.zeros(st.n_fibres)
        dys = np.zeros(st.n_fibres)
        for k, e in enumerate(super_rss.exposures):
            ox, oy = track_offset(tracks.get(e.exposure_id), lam)
            sel = st.exposure == k
            dxs[sel], dys[sel] = ox, oy
        cosd = np.cos(np.radians(st.dec))
        new[ch] = dataclasses.replace(st, ra=st.ra - dxs / (3600.0 * cosd),
                                      dec=st.dec - dys / 3600.0)
    return dataclasses.replace(super_rss, channels=new)


def slice_edges(lo, hi, tracks):
    """Edges of the slices of [lo, hi]: equal steps of refractivity, each moving the largest
    track by less than MAX_STEP."""
    amax = max([np.hypot(t['ax'], t['ay']) for t in tracks.values() if t is not None] or [0.0])
    n = max(1, int(np.ceil(abs(dn(lo) - dn(hi)) * amax / MAX_STEP)))
    lam = np.linspace(lo, hi, 4000)
    targets = np.linspace(dn(lo), dn(hi), n + 1)
    edges = np.interp(targets[::-1], dn(lam)[::-1], lam[::-1])[::-1]   # dn falls with lambda
    edges[0], edges[-1] = lo, hi
    return edges


def _meta(n):
    return dict(DARCORR=True, DARNSLC=int(n), DARLREF=LAM_REF)


def dar_image(super_rss, wave_min, wave_max, tracks, ref_img, *, channels=None, **kwargs):
    """The DAR-corrected version of ``ref_img``, the uncorrected image of [wave_min, wave_max]
    built with the same ``kwargs`` (see :func:`~llamas_pyjamas.Combine.coadd.coadd_image`), on
    its grid and with its depth maps. ``ref_img`` is changed in place and returned."""
    from llamas_pyjamas.Combine.coadd import coadd_image
    ny, nx = ref_img.data.shape
    kwargs = {k: v for k, v in kwargs.items() if k not in ('center', 'grid', 'depth')}
    kwargs.setdefault('bunit', super_rss.bunit)
    edges = slice_edges(wave_min, wave_max, tracks)
    tot = np.zeros((ny, nx))
    totv = np.zeros((ny, nx))
    nfin = np.zeros((ny, nx))
    for s0, s1 in zip(edges[:-1], edges[1:]):
        ft = shifted(super_rss, tracks, 0.5 * (s0 + s1), channels).collapse_band(
            s0, s1, channels=channels)
        try:
            part = coadd_image(ft, grid=(ref_img.wcs, ny, nx), depth=False, **kwargs)
        except ValueError:                               # no valid fibres in this slice
            continue
        f = np.isfinite(part.data) & np.isfinite(part.var)
        tot[f] += part.data[f]
        totv[f] += part.var[f]
        nfin += f
    n = len(edges) - 1
    with np.errstate(invalid='ignore', divide='ignore'):
        sc = n / nfin                                    # a pixel missing from some slices
        ref_img.data = np.where(nfin > 0, tot * sc, np.nan)
        ref_img.var = np.where(nfin > 0, totv * sc ** 2, np.nan)
    ref_img.data[ref_img.coverage < 1] = np.nan
    ref_img.var[ref_img.coverage < 1] = np.nan
    ref_img.meta.update(_meta(n))
    return ref_img


def dar_cube(super_rss, channel, tracks, *, dwave=None, wave_range=None, pixscale=0.5,
             kernel='gaussian', kernel_fwhm=0.9, grid=None, **kwargs):
    """The DAR-corrected cube of ``channel``, on the grid and wavelength axis that
    :func:`~llamas_pyjamas.Combine.cube.combine_cube` gives with the same arguments."""
    from llamas_pyjamas.Combine.cube import CoaddCube, _wave_grid, _wcs3d, combine_cube, field_grid
    st = super_rss.channels[channel]
    wl, dwave = _wave_grid(st, dwave, wave_range)
    if grid is None:
        grid = field_grid(super_rss, [channel], pixscale=pixscale, kernel=kernel,
                          kernel_fwhm=kernel_fwhm, center=kwargs.pop('center', None))
    edges = slice_edges(wl[0], wl[-1], tracks)
    idx = np.unique(np.clip(np.searchsorted(wl, edges), 0, wl.size))
    idx[0], idx[-1] = 0, wl.size
    parts = []
    for i0, i1 in zip(idx[:-1], idx[1:]):
        if i1 <= i0:
            continue
        moved = shifted(super_rss, tracks, 0.5 * (wl[i0] + wl[i1 - 1]), [channel])
        c = combine_cube(moved, channel, dwave=dwave, wave_range=(wl[i0], wl[i1 - 1]),
                         pixscale=pixscale, kernel=kernel, kernel_fwhm=kernel_fwhm, grid=grid,
                         **kwargs)
        if c.data.shape[0] != i1 - i0:
            raise RuntimeError(f'cube chunk {i0}:{i1} came back with {c.data.shape[0]} planes')
        parts.append(c)
    meta = dict(parts[0].meta)
    meta.update(_meta(len(parts)))
    return CoaddCube(data=np.concatenate([p.data for p in parts]),
                     var=np.concatenate([p.var for p in parts]),
                     wave=np.concatenate([p.wave for p in parts]),
                     coverage=np.max([p.coverage for p in parts], axis=0),
                     nexp=np.max([p.nexp for p in parts], axis=0),
                     wcs=_wcs3d(grid[0], wl[0], dwave), bunit=parts[0].bunit, meta=meta)
