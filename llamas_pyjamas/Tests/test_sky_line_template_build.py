"""Template build helpers: sky-only rows, provenance stamping, at-line residual (Sky.skyLineTemplate)."""

import os
import tempfile
import types
import unittest

import numpy as np
from astropy.io import fits

from llamas_pyjamas.Sky.skyLineRefine import _load_channel_templates, _template_paths
from llamas_pyjamas.Sky.skyLineTemplate import (N_SLITBIN, OFF, PACKAGED_DIR, _sky_rows,
                                                at_line_residual, load_template, save_template,
                                                select_packaged_template, templates_from_profiles)


def _ext(nf=20, nx=200, peak=100.0, amp=2000.0, resid=0.0):
    x = np.arange(nx, dtype=float)
    w = np.tile(5500.0 + 1.2 * x, (nf, 1))
    u = (x - peak) / 1.4
    sky = np.tile(50.0 + amp * np.exp(-0.5 * u ** 2), (nf, 1))
    counts = sky + resid * amp * u * np.exp(-0.5 * u ** 2)
    return types.SimpleNamespace(wave=w, counts=counts, sky=sky, xshift=np.tile(x, (nf, 1)))


class TestSkyRows(unittest.TestCase):

    def test_uses_recorded_sky_fibres(self):
        e = _ext(); e.sky_fibre_mask = np.zeros(20, bool); e.sky_fibre_mask[[2, 5]] = True
        rows, used = _sky_rows(e, 20, True)
        self.assertEqual(list(rows), [2, 5]); self.assertTrue(used)

    def test_falls_back_to_all_fibres(self):
        rows, used = _sky_rows(_ext(), 20, True)          # older pkl: no mask
        self.assertEqual(len(rows), 20); self.assertFalse(used)
        e = _ext(); e.sky_fibre_mask = np.ones(20, bool)
        self.assertEqual(len(_sky_rows(e, 20, False)[0]), 20)


class TestAtLineResidual(unittest.TestCase):

    def test_residual_scales_with_the_leftover(self):
        md = [{'channel': 'green', 'bench': 1, 'side': 'A'}]
        clean = at_line_residual([_ext(resid=0.0)], md, 'green', [5620.0])['1A']
        bad = at_line_residual([_ext(resid=0.05)], md, 'green', [5620.0])['1A']
        self.assertLess(np.median(clean), 1e-6)
        self.assertGreater(np.median(bad), 0.01)


class TestProvenance(unittest.TestCase):

    def test_meta_round_trip(self):
        stacks = {'1A': [[np.full(OFF.size, 0.01 * (k + 1))] for k in range(N_SLITBIN)]}
        T, off, diag = templates_from_profiles(stacks, 'green')
        meta = {'frames': ['a.pkl', 'b.pkl'], 'dates': ['2026-10-02', '2026-10-01'],
                'extmeth': 'horne', 'pipever': 'abc123', 'lines': [5577.34, 6300.30],
                'sky_only': True, 'heldout': {'1A': -0.25}}
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 't.fits')
            save_template(p, T, off, 'green', diag, meta)
            h = fits.getheader(p, 0)
            self.assertEqual((h['TNFRAME'], h['TDATE0'], h['TDATE1']), (2, '2026-10-01', '2026-10-02'))
            self.assertEqual((h['EXTMETH'], h['PIPEVER'], h['SKYONLY'], h['NLINES']),
                             ('horne', 'abc123', True, 2))
            self.assertAlmostEqual(fits.getheader(p, 1)['HOGAIN'], -0.25)
            t2, o2 = load_template(p, 'green')
            np.testing.assert_allclose(t2['1A'], T['1A'], rtol=1e-6)
            np.testing.assert_allclose(o2, OFF, atol=1e-9)



def _write_template(d, channel, tag, date0, date1, extmeth):
    stacks = {'1A': [[np.full(OFF.size, 0.01)] for _ in range(N_SLITBIN)]}
    T, off, diag = templates_from_profiles(stacks, channel)
    p = os.path.join(d, f'line_template_{channel}_{tag}.fits')
    save_template(p, T, off, channel, diag, {'dates': [date0, date1], 'extmeth': extmeth})
    return p


class TestAutoSelection(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); d = self.tmp.name
        self.oct = _write_template(d, 'red', '2026-10', '2026-10-01', '2026-10-02', 'horne')
        self.mar = _write_template(d, 'red', '2027-03', '2027-03-10', '2027-03-12', 'horne')
        self.box = _write_template(d, 'red', '2027-02', '2027-02-01', '2027-02-01', 'boxcar')

    def tearDown(self):
        self.tmp.cleanup()

    def test_nearest_date_same_method(self):
        d = self.tmp.name
        self.assertEqual(select_packaged_template('red', '2026-10-02', 'horne', d), (self.oct, []))
        self.assertEqual(select_packaged_template('red', '2027-02-20T03:00:00', 'horne', d)[0], self.mar)
        self.assertEqual(select_packaged_template('red', '2027-02-01', 'boxcar', d)[0], self.box)
        self.assertEqual(select_packaged_template('red', '2026-12-01', 'optimal', d)[0], self.oct)

    def test_warnings(self):
        d = self.tmp.name
        p, w = select_packaged_template('red', '2026-10-02', 'legacy', d)
        self.assertEqual(p, self.oct); self.assertIn('extraction method', w[0])
        p, w = select_packaged_template('red', '2028-06-01', 'horne', d)
        self.assertEqual(p, self.mar); self.assertIn('days from the frame', w[0])
        self.assertEqual(select_packaged_template('green', '2026-10-02', 'horne', d), (None, []))

    def test_paths_from_config(self):
        self.assertEqual(_template_paths('/x/t_{channel}.fits')['red'], '/x/t_red.fits')
        self.assertEqual(_template_paths('/x/t.fits')['green'], '/x/t.fits')


class TestPackaged(unittest.TestCase):

    def test_october_templates_resolve(self):
        hdr = {'DATE-OBS': '2026-10-02', 'EXTMETH': 'horne'}
        paths = _template_paths('auto', hdr)
        self.assertEqual(sorted(paths), ['green', 'red'])
        for chan in ('green', 'red'):
            self.assertEqual(os.path.dirname(paths[chan]), PACKAGED_DIR)
            self.assertTrue(paths[chan].endswith(f'line_template_{chan}_2026-10.fits'))
        T, off, used = _load_channel_templates({'sky_line_template': 'auto'}, hdr)
        self.assertEqual(sorted(T), ['green', 'red']); self.assertEqual(len(T['red']), 8)
        self.assertEqual(T['red']['1A'].shape, (N_SLITBIN, OFF.size))
        self.assertEqual(used, paths)
        self.assertEqual(_load_channel_templates({}, hdr), (None, None, {}))


if __name__ == '__main__':
    unittest.main()
