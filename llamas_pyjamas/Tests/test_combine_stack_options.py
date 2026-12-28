"""Stack options of the combine: camera down-weighting, the dichroic crossover trim, the weights
along wavelength of a band image, and the per-channel kernel defaults."""
import numpy as np

from llamas_pyjamas.Combine.coadd import DEFAULT_KERNEL_FWHM, combine_image, default_kernel_fwhm
from llamas_pyjamas.Combine.superRSS import (CROSSOVER_A, ChannelStack, ExposureMeta, SuperRSS,
                                             wave_weighted)

NSIDE, NW = 10, 400
PITCH = 0.75 / 3600.0


def _stack(channel='green', w0=5000.0, nexp=2, level=10.0, shift=0.4):
    """nexp exposures of a square fibre grid, offset by ``shift`` fibres, flat spectra at ``level``,
    unit variance. Exposure 0 is benchside 2B, the rest 1A."""
    ra, dec, expo, side = [], [], [], []
    for e in range(nexp):
        gx, gy = np.meshgrid(np.arange(NSIDE) * PITCH + e * shift * PITCH, np.arange(NSIDE) * PITCH)
        ra.append(gx.ravel()); dec.append(gy.ravel())
        expo.append(np.full(NSIDE * NSIDE, e))
        side.append(np.full(NSIDE * NSIDE, '2B' if e == 0 else '1A'))
    ra, dec, expo, side = (np.concatenate(a) for a in (ra, dec, expo, side))
    n = ra.size
    wave = np.tile(w0 + 1.2 * np.arange(NW), (n, 1))
    st = ChannelStack(channel, ra, dec, wave, np.full((n, NW), level, np.float32), np.ones((n, NW)),
                      np.zeros((n, NW), bool), np.full(n, 0.487), expo,
                      nobridge=np.zeros((n, NW), bool), benchside=side)
    return SuperRSS('test', 'flam', 'adu',
                    exposures=[ExposureMeta(f'e{e}', '', 1800.0, 1.2, float(e)) for e in range(nexp)],
                    channels={channel: st})


def test_downweighted_camera_only_fills_where_it_is_alone():
    sr = _stack()
    st = sr.channels['green']
    st.flux[st.exposure == 0] = 30.0                      # the poor camera reads high
    n = sr.downweight_cameras('green:2B')
    assert n == {'green:2B': NSIDE * NSIDE}
    assert sr.provenance()['DWGTCAM'] == 'green:2B' and sr.provenance()['DWGTFAC'] == 1.0e4
    img = combine_image(sr, 4999.0, 5000.0 + 1.2 * NW, units="flux", kernel_fwhm=0.65)
    per_px = img.data / NW
    both = img.nexp == 2
    assert both.any()
    # the good camera sets the value; a pixel it reaches only with its kernel wing (weight
    # e^-4.5) still takes ~1% from the poor one at 1e-4 of the weight
    assert np.nanmedian(np.abs(per_px[both] - 10.0)) < 0.02
    assert np.nanmax(np.abs(per_px[both] - 10.0)) < 0.5
    alone = (img.nexp == 1) & np.isfinite(img.data)
    # the strip only exposure 0 reaches (lowest RA = highest x) keeps the poor camera's value
    assert np.isclose(per_px[alone], 30.0, atol=0.05).any()


def test_crossover_trim_masks_green_redward_and_red_blueward():
    for ch, w0 in (('green', CROSSOVER_A - 240.0), ('red', CROSSOVER_A - 240.0)):
        sr = _stack(ch, w0=w0)
        st = sr.channels[ch]
        n = sr.trim_crossover()
        cut = (st.wave > CROSSOVER_A) if ch == 'green' else (st.wave < CROSSOVER_A)
        assert n[ch] == int(cut.sum()) > 0
        assert st.mask[cut].all() and not st.mask[~cut].any()
        assert np.isinf(st.var[cut]).all()
        assert sr.provenance()['XOVERTRM'] == CROSSOVER_A


def test_wave_weight_downweights_noisy_wavelengths_and_keeps_a_flat_spectrum():
    sr = _stack()
    st = sr.channels['green']
    noisy = st.wave > 5240.0                              # second half: 9x the variance (sky lines)
    st.var[noisy] = 9.0
    lo, hi = 5000.0, 5000.0 + 1.2 * (NW - 1)
    out, info = wave_weighted(sr, lo, hi)
    assert st.flux.max() == 10.0                          # the input is not changed
    assert info['LAMEFF'] < info['LAMMEAN'] - 80.0        # pulled toward the quiet half
    assert info['WIDEFF'] < 0.8 * info['WIDFULL']
    wimg = combine_image(sr, lo, hi, units='flux', kernel_fwhm=0.65, wave_weight=True)
    img = combine_image(sr, lo, hi, units='flux', kernel_fwhm=0.65)
    core = img.nexp == 2
    # weights have mean 1 over the band: a flat spectrum sums to the same value...
    assert np.allclose(wimg.data[core], img.data[core], rtol=0.01)
    # ...with less noise
    assert np.nanmedian(wimg.var[core] / img.var[core]) < 0.5
    assert wimg.meta['WAVEWGT'] and abs(wimg.meta['LAMEFF'] - info['LAMEFF']) < 0.1


def test_default_kernel_is_per_channel():
    assert default_kernel_fwhm(['blue']) == DEFAULT_KERNEL_FWHM['blue'] == 0.75
    assert default_kernel_fwhm(['green']) == 0.65 and default_kernel_fwhm(['red']) == 0.65
    assert default_kernel_fwhm(['green', 'blue']) == 0.75
    assert default_kernel_fwhm(None) == 0.75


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
