"""Combine/dar.py: a source that walks with wavelength, differently in each exposure, is tracked
per exposure and put back in one place in the stacked image and cube."""
import numpy as np

from llamas_pyjamas.Combine.coadd import combine_image
from llamas_pyjamas.Combine.cube import combine_cube
from llamas_pyjamas.Combine.dar import LAM_REF, dar_cube, dn, measure_tracks, track_offset
from llamas_pyjamas.Combine.superRSS import ChannelStack, ExposureMeta, SuperRSS

PITCH = 0.75                                   # arcsec, hexagonal lattice
NX, NY, NW = 16, 18, 120
BANDS = {'blue': (3650.0, 4900.0), 'green': (4650.0, 7050.0), 'red': (6750.0, 9350.0)}
#: the track (ax, ay) of each exposure, arcsec per 1e-6 of refractivity (3700->9300 A is ~11.6)
TRACKS = [(0.10, -0.06), (-0.08, 0.09), (0.02, 0.12), (-0.11, -0.03)]
SRC = (6.3, 5.9)                               # arcsec, source position at LAM_REF
SIG = 0.55                                     # arcsec


def _stack(seed=1):
    rng = np.random.default_rng(seed)
    exps, chans = [], {}
    acc = {c: dict(ra=[], dec=[], wave=[], flux=[], expo=[]) for c in BANDS}
    for e, (ax, ay) in enumerate(TRACKS):
        ox, oy = rng.uniform(-0.6, 0.6, 2)
        jj, ii = np.meshgrid(np.arange(NY), np.arange(NX), indexing='ij')
        x = (ii + 0.5 * (jj % 2)).ravel() * PITCH + ox
        y = jj.ravel() * PITCH * np.sqrt(3) / 2 + oy
        for c, (lo, hi) in BANDS.items():
            w = np.linspace(lo, hi, NW)
            sx = SRC[0] + ax * dn(w)                              # the source walks with wavelength
            sy = SRC[1] + ay * dn(w)
            r2 = (x[:, None] - sx[None, :]) ** 2 + (y[:, None] - sy[None, :]) ** 2
            f = 100.0 * np.exp(-0.5 * r2 / SIG ** 2) + rng.normal(0, 0.3, r2.shape)
            a = acc[c]
            a['ra'].append(-x / 3600.0); a['dec'].append(y / 3600.0)   # +x east = decreasing RA sign
            a['wave'].append(np.tile(w, (x.size, 1))); a['flux'].append(f)
            a['expo'].append(np.full(x.size, e))
        exps.append(ExposureMeta(f'e{e}', '', 1800.0, 1.5, float(e)))
    for c, a in acc.items():
        flux = np.concatenate(a['flux'])
        chans[c] = ChannelStack(c, np.concatenate(a['ra']), np.concatenate(a['dec']),
                                np.concatenate(a['wave']), flux.astype(np.float32),
                                np.full(flux.shape, 0.09), np.zeros(flux.shape, bool),
                                np.full(flux.shape[0], 0.487), np.concatenate(a['expo']),
                                nobridge=np.zeros(flux.shape, bool))
    return SuperRSS('test', 'flam', 'adu', exposures=exps, channels=chans)


#: sky position of the source at LAM_REF, deg (RA = -x: the stack above puts +x at lower RA, so a
#: track's east component is -ax)
SRC_SKY = (-SRC[0] / 3600.0, SRC[1] / 3600.0)


def _centroid(img2d, wcs):
    d = np.where(np.isfinite(img2d), img2d, 0.0)
    d = np.clip(d - np.median(d), 0, None)
    yy, xx = np.mgrid[0:d.shape[0], 0:d.shape[1]]
    ra, dec = wcs.pixel_to_world_values((d * xx).sum() / d.sum(), (d * yy).sum() / d.sum())
    ra = (ra + 180.0) % 360.0 - 180.0
    return (ra - SRC_SKY[0]) * 3600.0, (dec - SRC_SKY[1]) * 3600.0


def test_tracks_are_recovered_per_exposure():
    sr = _stack()
    tracks = measure_tracks(sr, [SRC_SKY])
    for e, (ax, ay) in enumerate(TRACKS):
        t = tracks[f'e{e}']
        assert t is not None and t['rms'] < 0.05
        assert abs(t['ax'] - (-ax)) < 0.01 and abs(t['ay'] - ay) < 0.01     # east = -x here
        assert track_offset(t, LAM_REF) == (0.0, 0.0)


def test_image_and_cube_put_the_source_back():
    sr = _stack()
    tracks = measure_tracks(sr, [SRC_SKY])
    kw = dict(channels=['blue'], units='flux', kernel_fwhm=0.75)
    raw = combine_image(sr, 3700.0, 4000.0, **kw)
    fix = combine_image(sr, 3700.0, 4000.0, dar_tracks=tracks, **kw)
    assert fix.meta['DARCORR'] and fix.meta['DARNSLC'] >= 2
    # every exposure walks a different way, so the uncorrected stack is smeared, not shifted
    assert np.nanmax(fix.data) > 1.25 * np.nanmax(raw.data)
    assert np.hypot(*_centroid(fix.data, fix.wcs)) < 0.08
    assert np.isclose(np.nansum(fix.data), np.nansum(raw.data), rtol=0.03)   # flux is kept

    one = dataclass_one_exposure(sr, 0)
    t0 = {'e0': tracks['e0']}
    cube_raw = combine_cube(one, 'blue', kernel_fwhm=0.75)
    cube = dar_cube(one, 'blue', t0, kernel_fwhm=0.75)
    assert cube.data.shape == cube_raw.data.shape and np.allclose(cube.wave, cube_raw.wave)
    first, last = 3, cube.data.shape[0] - 4
    walk_raw = np.subtract(_centroid(cube_raw.data[first], cube_raw.wcs.celestial),
                           _centroid(cube_raw.data[last], cube_raw.wcs.celestial))
    walk = np.subtract(_centroid(cube.data[first], cube.wcs.celestial),
                       _centroid(cube.data[last], cube.wcs.celestial))
    assert np.hypot(*walk_raw) > 0.5 and np.hypot(*walk) < 0.1


def dataclass_one_exposure(sr, k):
    import dataclasses
    from llamas_pyjamas.Combine.spectrum import _subselect
    return dataclasses.replace(sr, exposures=sr.exposures[:k + 1], channels={
        c: _subselect(st, st.exposure == k) for c, st in sr.channels.items()})


if __name__ == '__main__':
    import sys
    bad = 0
    for k, v in sorted(globals().items()):
        if k.startswith('test_') and callable(v):
            try:
                v()
                print('PASS', k)
            except Exception as exc:                                  # noqa: BLE001
                bad += 1
                print('FAIL', k, repr(exc))
    sys.exit(1 if bad else 0)
