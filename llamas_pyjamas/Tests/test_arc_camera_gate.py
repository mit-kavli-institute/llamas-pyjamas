"""Helpers of the refineArcX2D camera quality gate (Arc.arcSurface)."""

import unittest

import numpy as np

from llamas_pyjamas.Arc.arcSurface import _pooled_rms, _reference_fit_rms


class TestPooledRms(unittest.TestCase):

    def test_empty(self):
        rms, n = _pooled_rms([])
        self.assertTrue(np.isnan(rms))
        self.assertEqual(n, 0)

    def test_values(self):
        rms, n = _pooled_rms([np.array([3.0, -4.0]), np.array([0.0, np.nan])])
        self.assertEqual(n, 3)
        self.assertAlmostEqual(rms, np.sqrt(25.0 / 3.0))


class TestReferenceFitRms(unittest.TestCase):

    def setUp(self):
        self.x = np.arange(2048, dtype=float)
        self.targets = np.linspace(200, 1800, 12)       # catalogue lines in xshift space

    def _detections(self, offset):
        """Every fibre detects each line at its true pixel = target + offset."""
        tc = self.targets + offset
        return [(tc.copy(), np.full(tc.size, 0.05)) for _ in range(5)]

    def test_exact_solution_gives_zero(self):
        xshift = np.tile(self.x, (5, 1))
        rms, n = _reference_fit_rms(self._detections(0.0), xshift, np.zeros(5, bool),
                                    self.targets, self.x, match_tol=4.0)
        self.assertEqual(n, 60)
        self.assertAlmostEqual(rms, 0.0, places=6)

    def test_offset_solution_reports_its_error(self):
        xshift = np.tile(self.x, (5, 1))
        rms, n = _reference_fit_rms(self._detections(1.5), xshift, np.zeros(5, bool),
                                    self.targets, self.x, match_tol=4.0)
        self.assertEqual(n, 60)
        self.assertAlmostEqual(rms, 1.5, places=6)

    def test_offset_beyond_window_loses_coverage(self):
        xshift = np.tile(self.x, (5, 1))
        _, n = _reference_fit_rms(self._detections(8.0), xshift, np.zeros(5, bool),
                                  self.targets, self.x, match_tol=4.0)
        self.assertEqual(n, 0)


if __name__ == '__main__':
    unittest.main()
