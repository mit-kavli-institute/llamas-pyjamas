"""Combine.spectrum.aperture_error: the error of a cube aperture spectrum taken from the fibres
matches its measured scatter; the cube variance summed as independent pixels is too small."""
import numpy as np

from llamas_pyjamas.Combine.cube import combine_cube
from llamas_pyjamas.Combine.spectrum import aperture_error
from llamas_pyjamas.Combine.superRSS import ChannelStack, ExposureMeta, SuperRSS

PITCH = 0.75
NX, NY, NW, NEXP = 14, 16, 400, 6
SRC = (5.2, 5.6)                               # arcsec
SIG_PSF, NOISE = 0.5, 2.0
RADIUS = 2.0


def _stack(seed=4):
    rng = np.random.default_rng(seed)
    w = 5000.0 + 1.2 * np.arange(NW)
    ra, dec, flux, expo = [], [], [], []
    for e in range(NEXP):
        ox, oy = rng.uniform(-0.7, 0.7, 2)
        jj, ii = np.meshgrid(np.arange(NY), np.arange(NX), indexing='ij')
        x = (ii + 0.5 * (jj % 2)).ravel() * PITCH + ox
        y = jj.ravel() * PITCH * np.sqrt(3) / 2 + oy
        amp = 60.0 * np.exp(-0.5 * ((x - SRC[0]) ** 2 + (y - SRC[1]) ** 2) / SIG_PSF ** 2)
        flux.append(amp[:, None] + rng.normal(0, NOISE, (x.size, NW)))
        ra.append(-x / 3600.0); dec.append(y / 3600.0); expo.append(np.full(x.size, e))
    flux = np.concatenate(flux)
    st = ChannelStack('green', np.concatenate(ra), np.concatenate(dec), np.tile(w, (flux.shape[0], 1)),
                      flux.astype(np.float32), np.full(flux.shape, NOISE ** 2),
                      np.zeros(flux.shape, bool), np.full(flux.shape[0], 0.487),
                      np.concatenate(expo), nobridge=np.zeros(flux.shape, bool))
    sr = SuperRSS('test', 'flam', 'adu',
                  exposures=[ExposureMeta(f'e{e}', '', 1800.0, 1.2, float(e)) for e in range(NEXP)],
                  channels={'green': st})
    return sr, w


def test_fibre_error_matches_the_scatter_and_the_cube_variance_does_not():
    sr, w = _stack()
    cube = combine_cube(sr, 'green', wave_range=(w[0], w[-1]), kernel_fwhm=0.65)
    assert np.allclose(cube.wave, w)                      # no spectral resampling in this test
    ra0, dec0 = -SRC[0] / 3600.0, SRC[1] / 3600.0
    ny, nx = cube.data.shape[1:]
    yy, xx = np.mgrid[0:ny, 0:nx]
    pra, pdec = cube.wcs.celestial.pixel_to_world_values(xx, yy)
    pra = (pra + 180.0) % 360.0 - 180.0
    ap = np.hypot((pra - ra0) * 3600.0, (pdec - dec0) * 3600.0) < RADIUS
    spec = cube.data[:, ap].sum(axis=1)
    measured = np.std(spec - np.median(spec))             # the source spectrum is flat
    naive = np.sqrt(np.median(cube.var[:, ap].sum(axis=1)))
    err = aperture_error(sr, 'green', ra0, dec0, cube.wave, spec, radius_arcsec=RADIUS)
    assert np.isfinite(err).all()
    assert abs(np.median(err) / measured - 1.0) < 0.2     # the fibres give the measured noise
    assert naive < 0.7 * measured                         # independent cube pixels do not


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
