"""SuperRSS.reject_outliers: a single-exposure event is masked; sources and noise are not."""
import numpy as np

from llamas_pyjamas.Combine.superRSS import ChannelStack, ExposureMeta, SuperRSS

NEXP, NSIDE, NW = 7, 12, 300
PITCH = 0.75 / 3600.0                          # deg
SIGMA = 1.0


def _field(seed=0):
    """NEXP dithered exposures of a square fibre grid: noise, one point source, one sky position
    with a hit in exposure 3 only."""
    rng = np.random.default_rng(seed)
    ra, dec, flux, wave, expo = [], [], [], [], []
    src = (5.3 * PITCH, 6.1 * PITCH)                                 # source position (deg offsets)
    for e in range(NEXP):
        dx, dy = rng.uniform(-1.5, 1.5, 2) * PITCH
        gx, gy = np.meshgrid(np.arange(NSIDE) * PITCH + dx, np.arange(NSIDE) * PITCH + dy)
        r = np.hypot(gx.ravel() - src[0], gy.ravel() - src[1]) * 3600.0
        amp = 400.0 * np.exp(-0.5 * (r / 0.45) ** 2) * (1.0 + 0.15 * rng.normal())   # seeing/transparency
        f = rng.normal(0, SIGMA, (NSIDE * NSIDE, NW)) + amp[:, None]
        ra.append(gx.ravel()); dec.append(gy.ravel()); flux.append(f)
        wave.append(np.tile(7000.0 + 1.5 * np.arange(NW) + 0.3 * e, (NSIDE * NSIDE, 1)))
        expo.append(np.full(NSIDE * NSIDE, e))
    ra, dec = np.concatenate(ra), np.concatenate(dec)
    flux, wave, expo = np.concatenate(flux), np.concatenate(wave), np.concatenate(expo)
    hit = np.where((expo == 3) & (np.abs(ra - 9 * PITCH) < 1.2 * PITCH) & (np.abs(dec - 2 * PITCH) < 0.6 * PITCH))[0]
    flux[hit, 100:104] += 5000.0
    st = ChannelStack('red', ra, dec, wave, flux, np.full(flux.shape, SIGMA ** 2), np.zeros(flux.shape, bool),
                      np.full(ra.size, 0.487), expo, nobridge=np.zeros(flux.shape, bool))
    sr = SuperRSS('test', 'flam', 'adu', exposures=[ExposureMeta(f'e{e}', '', 1800.0, 1.2, 0.0) for e in range(NEXP)],
                  channels={'red': st})
    return sr, hit, src


def test_single_exposure_hit_is_masked():
    sr, hit, _src = _field()
    assert hit.size >= 2
    n = sr.reject_outliers()
    st = sr.channels['red']
    assert st.mask[hit, 100:104].all()
    assert np.isinf(st.var[hit, 101]).all() and st.nobridge[hit, 101].all()
    assert n['red'] >= hit.size * 4


def test_source_and_noise_are_kept():
    sr, hit, src = _field(seed=3)
    sr.reject_outliers()
    st = sr.channels['red']
    other = np.ones(st.n_fibres, bool)
    other[hit] = False
    assert st.mask[other].mean() < 1e-4                               # noise: ~nothing masked
    r = np.hypot(st.ra - src[0], st.dec - src[1]) * 3600.0
    assert st.mask[r < 0.6].mean() < 1e-3                             # the source core is untouched


def test_too_few_exposures_is_a_noop():
    sr, _hit, _src = _field()
    st = sr.channels['red']
    keep = st.exposure < 3
    for k in ('ra', 'dec', 'wave', 'flux', 'var', 'mask', 'solid_angle', 'exposure', 'nobridge'):
        setattr(st, k, getattr(st, k)[keep])
    sr.exposures = sr.exposures[:3]
    assert sr.reject_outliers()['red'] == 0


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
