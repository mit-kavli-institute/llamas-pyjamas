"""Benchside-normalised sky-fibre selection (Sky.skyMask.benchside_normalise)."""

import unittest

import numpy as np
from astropy.io import fits

from llamas_pyjamas.Sky.skyConfig import SkySubtractConfig
from llamas_pyjamas.Sky.skyMask import benchside_normalise, build_sky_fiber_mask

BS = [f'{b}{s}' for b in '1234' for s in 'AB']


def _fibermap(benchsides):
    cols = [fits.Column(name='BENCHSIDE', format='2A', array=np.asarray(benchsides)),
            fits.Column(name='FIBER_ID', format='J', array=np.arange(len(benchsides)))]
    return fits.BinTableHDU.from_columns(cols).data


def _stepped_ifu(steps, nper=300, nwave=50, seed=1):
    """Blank-sky IFU whose benchsides differ only by multiplicative throughput steps."""
    rng = np.random.default_rng(seed)
    benchsides = np.repeat(BS, nper)
    level = np.repeat(steps, nper) * (1 + 0.02 * rng.standard_normal(benchsides.size))
    counts = level[:, None] * np.ones((benchsides.size, nwave))
    return counts, benchsides


class TestBenchsideNormalise(unittest.TestCase):

    def test_recovers_steps(self):
        steps = np.array([0.80, 1.00, 1.05, 0.95, 1.10, 1.00, 0.97, 1.20])
        counts, bs = _stepped_ifu(steps)
        wl = counts.sum(axis=1)
        _, factors = benchside_normalise(wl, np.ones(wl.size, bool), bs)
        got = np.array([factors[b] for b in BS])
        np.testing.assert_allclose(got / np.median(got), steps / np.median(steps), rtol=0.02)

    def test_clamp(self):
        steps = np.array([0.30, 1, 1, 1, 1, 1, 1, 1.0])
        counts, bs = _stepped_ifu(steps)
        _, factors = benchside_normalise(counts.sum(axis=1), np.ones(len(bs), bool), bs,
                                         clamp=0.3)
        self.assertAlmostEqual(factors['1A'], 0.7, places=6)

    def test_every_benchside_gets_sky_fibres(self):
        # A 15% step used to drop whole benchsides from the global 10-60 percentile cut.
        steps = np.array([0.85, 1.0, 1.0, 1.15, 1.0, 0.85, 1.0, 1.15])
        counts, bs = _stepped_ifu(steps)
        fm = _fibermap(bs)
        off = build_sky_fiber_mask(counts, fm, SkySubtractConfig(mask_benchside_norm=False)).mask
        on = build_sky_fiber_mask(counts, fm, SkySubtractConfig(mask_benchside_norm=True))
        per_off = [int((off & (bs == b)).sum()) for b in BS]
        per_on = [int((on.mask & (bs == b)).sum()) for b in BS]
        self.assertEqual(min(per_off), 0)
        self.assertGreater(min(per_on), 100)
        self.assertIn('benchside_norm', on.provenance)

    def test_object_on_core_benchside_not_scaled_in(self):
        # A bright object filling 35% of a core benchside must stay out of the sky set.
        counts, bs = _stepped_ifu(np.ones(8))
        core = np.where(bs == '4A')[0][:105]
        counts[core] *= 5.0
        m = build_sky_fiber_mask(counts, _fibermap(bs), SkySubtractConfig()).mask
        self.assertEqual(int(m[core].sum()), 0)


if __name__ == '__main__':
    unittest.main()
