"""CubeViewer and the stack options: the combine dialog's defaults, per-channel kernels and DAR in
combine_field_cubes, the 1/variance white light of a cube scene, and the fibre-based error the
scene gives a circular aperture. Qt runs under the offscreen platform."""
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from llamas_pyjamas.Combine.cube import combine_field_cubes  # noqa: E402
from llamas_pyjamas.Combine.dar import measure_tracks  # noqa: E402
from llamas_pyjamas.CubeViewer.cubeViewCube import CoaddCubeScene  # noqa: E402
from llamas_pyjamas.CubeViewer.cubeViewScene import combine  # noqa: E402
from llamas_pyjamas.Tests.test_aperture_error import RADIUS, SRC, _stack as _noise_stack  # noqa: E402
from llamas_pyjamas.Tests.test_combine_dar import SRC_SKY, _stack as _dar_stack  # noqa: E402

_app = QApplication.instance() or QApplication([])


def test_dialog_defaults_are_the_stack_defaults():
    from llamas_pyjamas.CubeViewer.cubeViewLlamas import CombineOptionsDialog
    d = CombineOptionsDialog()
    o = d.options()
    assert o['kernel_fwhm'] is None                       # per channel
    assert o['reject'] and o['crossover'] and not o['dar']
    assert o['downweight'] == '' and o['exclude'] == ''
    d.fwhm_auto.setChecked(False)
    d.fwhm.setValue(0.8)
    d.dar.setChecked(True)
    d.downweight.setText(' green:2B ')
    o = d.options()
    assert o['kernel_fwhm'] == 0.8 and o['dar'] and o['downweight'] == 'green:2B'


def test_field_cubes_take_per_channel_kernels_and_dar_tracks():
    sr = _dar_stack()
    cubes = combine_field_cubes(sr, kernel_fwhm=None)
    assert [cubes[c].meta['KERNFWHM'] for c in ('blue', 'green', 'red')] == [0.75, 0.65, 0.65]
    assert len({cubes[c].data.shape[1:] for c in cubes}) == 1          # one shared grid
    tracks = measure_tracks(sr, [SRC_SKY])
    fixed = combine_field_cubes(sr, kernel_fwhm=None, dar_tracks=tracks)
    assert fixed['blue'].meta['DARCORR'] and fixed['blue'].data.shape == cubes['blue'].data.shape
    # exposures walk in different directions: corrected, the blue-end source is sharper
    assert np.nanmax(fixed['blue'].data[3]) > 1.2 * np.nanmax(cubes['blue'].data[3])


def test_white_light_can_be_weighted_by_inverse_variance():
    sr, w = _noise_stack()
    st = sr.channels['green']
    st.var[:, w > 5240.0] *= 9.0                           # a noisy second half
    cube = combine_field_cubes(sr, kernel_fwhm=None)['green']
    scene = CoaddCubeScene({'green': cube}, super_rss=sr)
    plain, _wcs, meta = scene.collapse(w[0], w[-1])
    assert 'LAMEFF' not in meta
    scene.wave_weight = True
    wtd, _wcs, meta = scene.collapse(w[0], w[-1])
    assert meta['LAMEFF'][0] < np.mean(w) - 80.0          # pulled toward the quiet half
    iy, ix = np.unravel_index(np.nanargmax(plain), plain.shape)
    assert np.isclose(wtd[iy, ix], plain[iy, ix], rtol=0.05)   # a flat spectrum keeps its level


def test_circular_aperture_spectrum_gets_the_fibre_error():
    sr, w = _noise_stack()
    cube = combine_field_cubes(sr, kernel_fwhm=None, wave_range=(w[0], w[-1]))['green']
    scene = CoaddCubeScene({'green': cube}, super_rss=sr)
    px, py = cube.wcs.celestial.world_to_pixel_values(-SRC[0] / 3600.0, SRC[1] / 3600.0)
    x, y, rpix = float(px) + 1, float(py) + 1, RADIUS / 0.5             # DS9 pixels are 1-based
    members = scene.elements_within(x, y, rpix)
    spectra = combine(scene.spectra_of(members), mode='sum')
    assert spectra[0].error is None
    out = scene.aperture_errors(spectra, x, y, rpix)
    err, flux = out[0].error, out[0].flux
    assert err is not None and err.shape == flux.shape
    assert abs(np.nanmedian(err) / np.std(flux - np.median(flux)) - 1.0) < 0.2
    scene.super_rss = None                                 # an opened cube without its RSS files
    assert scene.aperture_errors(spectra, x, y, rpix)[0].error is None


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
