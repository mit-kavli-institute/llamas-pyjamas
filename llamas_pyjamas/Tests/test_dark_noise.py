"""Dark shot noise in the errors of frames with no dark subtracted (Bias.darkLlamas.noise_dark)."""

import unittest

import numpy as np

from llamas_pyjamas.Bias import darkLlamas as dl
from llamas_pyjamas.Extract.extractLlamas import dark_variance


def _group(mode, rexp, n=3):
    return dl.DarkGroup(mode=mode, rexptime=rexp, files=[f'd{i}' for i in range(n)],
                        dexptimes=[float(rexp)] * n)


class TestNoiseDark(unittest.TestCase):

    def test_frame_with_no_matching_dark_gets_the_longest_of_its_mode(self):
        groups = [_group('SLOW', 1800), _group('SLOW', 600), _group('FAST', 3600)]
        hdr = {'READ-MDE': 'SLOW', 'REXPTIME': 2700.0, 'DEXPTIME': 2700.0}
        # no dark within 10% and none >= 80% as long: nothing is subtracted ...
        self.assertIsNone(dl.match_dark(hdr, groups)[0])
        # ... but the 1800 s SLOW master sets the dark noise, scaled to 2700 s
        g, scale = dl.noise_dark(hdr, groups)
        self.assertEqual((g.mode, g.rexptime), ('SLOW', 1800))
        self.assertAlmostEqual(scale, 1.5)

    def test_no_dark_of_the_read_mode(self):
        self.assertEqual(dl.noise_dark({'READ-MDE': 'FAST', 'REXPTIME': 100.0},
                                       [_group('SLOW', 1800)]), (None, None))

    def test_no_exposure_time(self):
        self.assertEqual(dl.noise_dark({'READ-MDE': 'SLOW'}, [_group('SLOW', 1800)]),
                         (None, None))


class TestNoiseOnlyVariance(unittest.TestCase):

    def test_noise_only_dark_adds_its_shot_noise(self):
        # 40 DN/pixel of dark, gain 1, a 5-pixel aperture: var = 5 x 40 with c/N = 0
        dark = np.full((50, 30), 40.0)
        traces = np.full((1, 30), 25.0)
        var = dark_variance(dark, traces, 2.5, 5.0, 1.0, 2.5, 1.5, 0.0)
        np.testing.assert_allclose(var, 200.0, rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
