"""Linear (bottom/top stripe) edge-bias correction: Bias.biasChecking + guiExtract._apply_edge_bias."""

import csv
import os
import tempfile
import unittest

import numpy as np
from astropy.io import fits

from llamas_pyjamas.Bias.biasChecking import edge_linear_model, measure_edge_linear
from llamas_pyjamas.GUI.guiExtract import _apply_edge_bias, _write_edge_qa_rows

NY, NX = 400, 300


class _Tracer:
    """Minimal tracer: fibre pixels fill rows 40-359, so stripes are rows <20 and >379."""

    def __init__(self):
        self.fiberimg = -np.ones((NY, NX), dtype=int)
        self.fiberimg[40:360] = 0


def _frame(bottom, top, seed=0):
    """Frame whose bias ramps linearly from `bottom` (row 0) to `top` (row NY-1), plus noise."""
    rng = np.random.default_rng(seed)
    ramp = np.linspace(bottom, top, NY)
    return ramp[:, None] + rng.normal(0, 2.0, (NY, NX))


class TestEdgeLinear(unittest.TestCase):

    def setUp(self):
        self.mask = np.zeros((NY, NX), bool)
        self.mask[:20] = True
        self.mask[380:] = True

    def test_measures_both_stripes(self):
        fit = measure_edge_linear(_frame(-30.0, 5.0), self.mask)
        self.assertEqual(fit['status'], 'ok')
        model = edge_linear_model(fit, NY)
        np.testing.assert_allclose(model, np.linspace(-30.0, 5.0, NY), atol=0.5)

    def test_skips_when_a_stripe_is_missing(self):
        mask = self.mask.copy()
        mask[380:] = False
        self.assertEqual(measure_edge_linear(_frame(0, 10), mask)['status'], 'skipped')

    def test_apply_removes_ramp_and_writes_keys(self):
        hdr = fits.Header()
        corr, st = _apply_edge_bias(_frame(-30.0, 5.0), _Tracer(), hdr, '1', 'A', 'green',
                                    {'enabled': True, 'mode': 'linear', 'min_distance': 5})
        self.assertEqual(st['edge_src'], 'stripes-linear')
        rows = np.median(corr, axis=1)
        self.assertLess(np.ptp(rows), 1.5)
        # EDGESLP is the top-minus-bottom difference between the two stripe centres.
        expected = 35.0 * (hdr['EDGEYT'] - hdr['EDGEYB']) / (NY - 1)
        self.assertAlmostEqual(hdr['EDGESLP'], expected, delta=0.5)
        for k in ('EDGEBOT', 'EDGETOP', 'EDGEYB', 'EDGEYT', 'EDGEDC'):
            self.assertIn(k, hdr)

    def test_dc_mode_keeps_single_level(self):
        hdr = fits.Header()
        corr, st = _apply_edge_bias(_frame(-30.0, 5.0), _Tracer(), hdr, '1', 'A', 'green',
                                    {'enabled': True, 'mode': 'dc', 'min_distance': 5})
        self.assertEqual(st['edge_src'], 'stripes')
        self.assertGreater(np.ptp(np.median(corr, axis=1)), 30)

    def test_preapplied_is_not_repeated(self):
        hdr = fits.Header()
        _, _ = _apply_edge_bias(_frame(-30.0, 5.0), _Tracer(), hdr, '1', 'A', 'green',
                                {'enabled': True, 'mode': 'linear', 'min_distance': 5})
        data = _frame(-30.0, 5.0)
        out, st = _apply_edge_bias(data, _Tracer(), hdr, '1', 'A', 'green',
                                   {'enabled': True, 'mode': 'linear', 'min_distance': 5})
        self.assertIs(out, data)
        self.assertEqual(st['edge_src'], 'pre-applied')
        self.assertAlmostEqual(st['edge_slope'], hdr['EDGESLP'])

    def test_qa_csv_replaces_old_layout(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'edge_bias_levels.csv')
            with open(path, 'w', newline='') as fh:
                csv.writer(fh).writerow(['timestamp', 'science_file', 'camera'])
            st = {'color': 'green', 'bench': '1', 'side': 'A', 'edge_dc': 1.0, 'edge_npix': 10,
                  'level_stripes': 1.0, 'level_combined': float('nan'), 'edge_src': 'x',
                  'edge_bottom': -1.0, 'edge_top': 2.0, 'edge_slope': 3.0}
            _write_edge_qa_rows(path, 'f.fits', fits.Header(), [{'edge_stats': st}])
            with open(path, newline='') as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(rows[0][-1], 'edge_slope')
            self.assertEqual(len(rows[1]), len(rows[0]))
            self.assertTrue(os.path.exists(path + '.prev'))


if __name__ == '__main__':
    unittest.main()
