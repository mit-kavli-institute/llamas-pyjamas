"""The fibre flat's colour shape W_i from the twilight (fibre_flat_shape, FFVER 3).

Synthetic green 2B (dead fibre 49) from test_fibre_flat_fixes: the lamp smooth models are flat,
so any colour in the correction comes from the twilight. Each twilight fibre carries its own
linear colour tilt, a deep band inside the O2 B-band mask and a solar-like absorption line
common to all fibres.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from llamas_pyjamas.Flat.fibreFlat import FFVER, compute_fibre_flat_twilight
from llamas_pyjamas.Tests.test_fibre_flat_fixes import (DEAD, N_LIVE, N_WAVE, WAVE,
                                                        throughput_of, write_models)
from llamas_pyjamas.Tests.rss_fixtures import stage_name, write_rss
from llamas_pyjamas.reduce import stale_products
from llamas_pyjamas.Utils.deadfibers import live_fibre_ids


def tilt_of(fid):
    """A distinct colour tilt per fibre: +-10% end to end."""
    return 0.1 * np.cos(2.3 * fid)


def common_spectrum():
    """What every fibre sees: solar line at 5200 A and a 60%-deep band at 6880-6940 A."""
    s = 1.0 - 0.5 * np.exp(-0.5 * ((WAVE - 5200.0) / 4.0) ** 2)
    s[(WAVE > 6880) & (WAVE < 6940)] *= 0.4
    return s


def twilight(thin_fibre=None):
    physical = live_fibre_ids(N_LIVE, DEAD)
    x = (WAVE - WAVE.mean()) / (WAVE[-1] - WAVE[0])
    counts = np.array([5000.0 * throughput_of(p) * (1 + 2 * tilt_of(p) * x) * common_spectrum()
                       for p in physical])
    if thin_fibre is not None:
        counts[physical.index(thin_fibre), :int(0.7 * N_WAVE)] = 0.0   # 70% zero-filled
    ext = SimpleNamespace(counts=counts, wave=np.tile(WAVE, (N_LIVE, 1)), dead_fibers=DEAD)
    return ({'extractions': [ext], 'metadata': [{'channel': 'green', 'bench': '2', 'side': 'B'}],
             'primary_header': fits.Header()}, physical, counts)


def shapes(corr_file):
    with fits.open(corr_file) as h:
        d = h['green_2_B'].data
        c = np.asarray(d['CORRECTION'], float)
        return (np.asarray(d['FIBER_ID']), c / c.mean(axis=1, keepdims=True),
                h[0].header, h['green_2_B'].header)


def expected_shapes(counts):
    """Each fibre / the median fibre (the common spectrum divides out), mean 1."""
    r = counts / np.median(counts, axis=0)
    return r / r.mean(axis=1, keepdims=True)


def test_twilight_shape_recovers_each_fibres_colour(tmp_path):
    twi, physical, counts = twilight()
    ids, w, hdr, ext_hdr = shapes(compute_fibre_flat_twilight(twi, write_models(tmp_path),
                                                              str(tmp_path)))
    assert list(ids) == physical
    exp = expected_shapes(counts)
    # the colour of every fibre, through the masked band and the common absorption line
    # 0.7%: the per-pixel median fibre switches identity along the spectrum, so the ratio to
    # it has kinks the 51-px running median smooths over (the tilts are +-10%)
    np.testing.assert_allclose(w, exp, atol=7e-3)
    tilt_seen = w[:, -20:].mean(axis=1) - w[:, :20].mean(axis=1)
    assert np.corrcoef(tilt_seen, tilt_of(ids))[0, 1] > 0.99
    assert hdr['FFSHAPE'] == 'twilight' and hdr['WSHAPE'] == 'twilight' and hdr['NWLAMP'] == 0
    assert hdr['FFVER'] == FFVER and ext_hdr['WSHAPE'] == 'twilight'


def test_lamp_shape_ignores_the_twilight_colour(tmp_path):
    twi, _, _ = twilight()
    _, w, hdr, _ = shapes(compute_fibre_flat_twilight(twi, write_models(tmp_path),
                                                      str(tmp_path), shape='lamp'))
    np.testing.assert_allclose(w, 1.0, atol=1e-9)          # the flat lamp's shape
    assert hdr['FFSHAPE'] == 'lamp' and hdr['WSHAPE'] == 'lamp' and hdr['NWLAMP'] == N_LIVE


def test_thin_twilight_fibre_keeps_the_lamp_shape(tmp_path):
    twi, physical, _ = twilight(thin_fibre=120)
    ids, w, hdr, ext_hdr = shapes(compute_fibre_flat_twilight(twi, write_models(tmp_path),
                                                              str(tmp_path)))
    k = list(ids).index(120)
    np.testing.assert_allclose(w[k], 1.0, atol=1e-9)
    assert np.ptp(w[list(ids).index(121)]) > 0.05          # its neighbour has its colour
    assert hdr['WSHAPE'] == 'mixed' and hdr['NWLAMP'] == 1 and ext_hdr['NWLAMP'] == 1


def test_unknown_shape_is_refused(tmp_path):
    twi, _, _ = twilight()
    with pytest.raises(ValueError, match='fibre_flat_shape'):
        compute_fibre_flat_twilight(twi, write_models(tmp_path), str(tmp_path), shape='sky')


def test_older_fibre_flats_are_stale(tmp_path):
    ext = tmp_path / 'extractions'
    flat = ext / 'flat'
    flat.mkdir(parents=True)
    twi, _, _ = twilight()
    corr = compute_fibre_flat_twilight(twi, write_models(flat), str(flat))
    write_rss(stage_name(str(ext), 'green', 'ff'), stage='ff', header={'FFVER': FFVER})
    assert stale_products(str(ext), str(flat)) == []
    old_ff = write_rss(stage_name(str(ext), 'blue', 'ff'), stage='ff', header={'FFVER': 2})
    with fits.open(corr, mode='update') as h:
        del h[0].header['FFVER']                           # a corrections file from FFVER 2
    stale = dict(stale_products(str(ext), str(flat)))
    assert set(stale) == {corr, old_ff}
    assert 'colour shape' in stale[corr] and 'colour shape' in stale[old_ff]
