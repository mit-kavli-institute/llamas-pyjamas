"""Track-aperture (DAR-following) standard spectrum: total flux whatever the star's walk."""
import numpy as np

from llamas_pyjamas.Combine.spectrum import DARModel, measure_dar
from llamas_pyjamas.Combine.superRSS import ChannelStack, ExposureMeta, SuperRSS
from llamas_pyjamas.Flux.standardSpectrum import track_aperture_spectrum

RA0, DEC0 = 150.0, -5.0
PITCH = 0.75
SIGMA = 0.6                                  # arcsec, star PSF
TOTAL = 1000.0                               # counts/s per wavelength sample


def _track():
    # ~4" walk in Dec between 3500 and 9800 A, like oct26 night 2 (n-1 changes ~1.2e-5 there)
    return DARModel(ax=0.0, bx=0.0, ay=-4.0 / 1.2e-5, by=0.0, lam0=6500.0, ra0=RA0, dec0=DEC0)


def _field(track, dead=(), gap=None):
    """Square fibre grid, star with total TOTAL at the track position at every wavelength."""
    g = (np.arange(40) - 19.5) * PITCH
    xx, yy = np.meshgrid(g, g)
    dx, dy = xx.ravel(), yy.ravel()
    n = dx.size
    wave1 = np.linspace(4600.0, 9800.0, 400)
    wave = np.tile(wave1, (n, 1))
    cx, cy = track.center(wave1)
    area = PITCH * PITCH
    prof = np.exp(-0.5 * ((dx[:, None] - cx[None, :]) ** 2 + (dy[:, None] - cy[None, :]) ** 2)
                  / SIGMA ** 2) / (2 * np.pi * SIGMA ** 2)
    flux = (TOTAL * prof * area).astype(np.float32)
    mask = np.zeros((n, wave1.size), bool)
    for i in dead:
        mask[i, :] = True
    if gap is not None:
        i, lo, hi = gap
        mask[i, lo:hi] = True
    flux[mask] = 0.0
    cosd = np.cos(np.deg2rad(DEC0))
    st = ChannelStack(channel='green', ra=RA0 + dx / (cosd * 3600.0), dec=DEC0 + dy / 3600.0,
                      wave=wave, flux=flux, var=np.where(mask, np.inf, 1.0), mask=mask,
                      solid_angle=np.full(n, area), exposure=np.zeros(n, np.int32))
    sr = SuperRSS(field='t', plane='skysub', bunit='counts/s',
                  exposures=[ExposureMeta('e', 'e', 30.0, 1.9, 0.0)], channels={'green': st})
    return sr, dx, dy, wave1


def _core_fibre(dx, dy, track, lam):
    cx, cy = track.center(np.array([lam]))
    return int(np.argmin(np.hypot(dx - cx[0], dy - cy[0])))


def test_track_aperture_recovers_total_flux_at_every_wavelength():
    tr = _track()
    sr, *_ = _field(tr)
    sp = track_aperture_spectrum(sr, RA0, DEC0, tr, radius_arcsec=6.0)['green']
    core = (sp.wave > 4700) & (sp.wave < 9700)
    assert np.allclose(sp.flux[core], TOTAL, rtol=0.01)
    assert sp.filled_frac == 0.0


def test_fixed_aperture_loses_the_blue_and_the_track_does_not():
    tr = _track()
    sr, *_ = _field(tr)
    # a small aperture shows it: the star has walked ~1.2" by 4700 A
    fixed = track_aperture_spectrum(sr, RA0, DEC0, None, radius_arcsec=1.0)['green']
    follow = track_aperture_spectrum(sr, RA0, DEC0, tr, radius_arcsec=1.0)['green']
    blue = (fixed.wave > 4700) & (fixed.wave < 4800)
    red = (fixed.wave > 6400) & (fixed.wave < 6600)            # at lam0 the two agree
    assert np.median(fixed.flux[blue]) < 0.6 * np.median(follow.flux[blue])
    assert np.allclose(np.median(fixed.flux[red]), np.median(follow.flux[red]), rtol=0.02)


def test_dead_core_fibre_and_masked_gap_are_filled_not_counted_as_zero():
    tr = _track()
    sr0, dx, dy, wave1 = _field(tr)
    i = _core_fibre(dx, dy, tr, 6500.0)
    j = _core_fibre(dx, dy, tr, 9000.0)
    k = int(np.argmin(np.abs(wave1 - 9000.0)))
    sr, *_ = _field(tr, dead=(i,), gap=(j, k - 5, k + 5))
    sp = track_aperture_spectrum(sr, RA0, DEC0, tr, radius_arcsec=6.0)['green']
    core = (sp.wave > 4700) & (sp.wave < 9700)
    # without filling the dead core fibre would remove ~10% of the light
    assert np.allclose(sp.flux[core], TOTAL, rtol=0.03)
    assert 0.0 < sp.filled_frac < 0.2


def test_measure_dar_finds_the_walk():
    tr = _track()
    sr, *_ = _field(tr)
    got = measure_dar(sr, RA0, DEC0, radius_arcsec=3.0)
    assert got is not None
    for lam in (4700.0, 9500.0):
        (gx, gy), (tx, ty) = got.center(np.array([lam])), tr.center(np.array([lam]))
        assert abs(gx[0] - tx[0]) < 0.15 and abs(gy[0] - ty[0]) < 0.15
