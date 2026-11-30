"""Bias-first second pass with the night's traces (biasFirst.night_trace_redo, biasFirstResume)."""

import os
import tempfile
import time
import unittest

import numpy as np
from astropy.io import fits

from llamas_pyjamas.Bias.biasFirst import night_trace_redo, night_traces_missing, trace_file_id
from llamas_pyjamas.Bias.biasFirstResume import night_trace_pass


def _trace(d, color, bench, side):
    p = os.path.join(d, f'LLAMAS_{color}_{bench}_{side}_traces.pkl')
    with open(p, 'wb') as f:
        f.write(b'x')
    return p


def _bias_corrected(path, exts):
    """exts: list of (color, bench, side, EDGETRC, EDGETRID or None)."""
    hdus = [fits.PrimaryHDU()]
    for color, bench, side, src, tid in exts:
        h = fits.Header()
        h['COLOR'], h['BENCH'], h['SIDE'], h['EDGETRC'] = color.upper(), bench, side, src
        if tid is not None:
            h['EDGETRID'] = tid
        hdus.append(fits.ImageHDU(np.zeros((4, 4), np.float32), header=h))
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return path


class TestNightTraceRedo(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name
        self.traces = os.path.join(self.d, 'traces'); os.makedirs(self.traces)
        self.master = os.path.join(self.d, 'mastercalib'); os.makedirs(self.master)
        self.tb = _trace(self.traces, 'blue', 1, 'A')
        self.tg = _trace(self.traces, 'green', 1, 'A')

    def tearDown(self):
        self.tmp.cleanup()

    def test_master_traces_are_redone_when_night_traces_exist(self):
        p = _bias_corrected(os.path.join(self.d, 'f_bias_corrected.fits'),
                            [('blue', 1, 'A', 'mastercalib', 'm:1'),
                             ('green', 1, 'A', 'night', trace_file_id(self.tg)),
                             ('red', 1, 'A', 'mastercalib', 'm:1')])   # no red night trace
        self.assertEqual(night_trace_redo(p, self.traces, self.master), ['1A blue'])

    def test_night_trace_from_an_earlier_run_is_redone(self):
        p = _bias_corrected(os.path.join(self.d, 'f_bias_corrected.fits'),
                            [('green', 1, 'A', 'night', 'LLAMAS_green_1_A_traces.pkl:1')])
        self.assertEqual(night_trace_redo(p, self.traces, self.master), ['1A green'])

    def test_legacy_night_without_id_is_left_alone(self):
        p = _bias_corrected(os.path.join(self.d, 'f_bias_corrected.fits'),
                            [('green', 1, 'A', 'night', None)])
        self.assertEqual(night_trace_redo(p, self.traces, self.master), [])

    def test_nothing_when_the_run_uses_master_traces(self):
        p = _bias_corrected(os.path.join(self.d, 'f_bias_corrected.fits'),
                            [('blue', 1, 'A', 'mastercalib', 'm:1')])
        self.assertEqual(night_trace_redo(p, self.master, self.master), [])

    def test_missing_report(self):
        p = _bias_corrected(os.path.join(self.d, 'f_bias_corrected.fits'),
                            [('red', 1, 'A', 'mastercalib', 'm:1')])
        self.assertEqual(night_traces_missing({'raw': p}), ['1A red'])


class TestNightTracePass(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name
        self.traces = os.path.join(self.d, 'traces'); os.makedirs(self.traces)
        self.ext = os.path.join(self.d, 'extractions'); os.makedirs(self.ext)
        self.bc = os.path.join(self.d, 'bias_corrected'); os.makedirs(self.bc)
        tg = _trace(self.traces, 'green', 1, 'A')
        self.sci = os.path.join(self.d, 'LLAMAS_2026-10-02_01-00-00.0_SCI24_mef.fits')
        self.flat = os.path.join(self.d, 'LLAMAS_2026-10-01_19-00-00.0_CAL24_mef.fits')
        self.sci_bc = _bias_corrected(
            os.path.join(self.bc, 'LLAMAS_2026-10-02_01-00-00.0_SCI24_mef_bias_corrected.fits'),
            [('green', 1, 'A', 'night', trace_file_id(tg))])
        self.flat_bc = _bias_corrected(
            os.path.join(self.bc, 'LLAMAS_2026-10-01_19-00-00.0_CAL24_mef_bias_corrected.fits'),
            [('green', 1, 'A', 'mastercalib', 'm:1')])
        self.sci_rss = os.path.join(self.ext, 'LLAMAS_2026-10-02_01-00-00.0_RSS_green.fits')
        fits.PrimaryHDU().writeto(self.sci_rss)
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, since):
        return night_trace_pass(
            {self.sci: self.sci_bc, self.flat: self.flat_bc},
            {self.sci: 'science', self.flat: 'flat'}, self.traces, self.calls.append,
            dirs=[self.d, self.bc, self.ext], calib_dirs={'extraction_dir': self.ext},
            output_dir=self.d, protected=[], since=since)

    def test_fresh_run_redoes_only_and_moves_nothing(self):
        redo = self._run(since=time.time() - 3600)     # everything made by this run
        self.assertEqual(list(redo), [self.flat])
        self.assertEqual(self.calls, [self.flat])
        self.assertTrue(os.path.exists(self.sci_rss))
        self.assertTrue(os.path.exists(self.sci_bc))

    def test_resumed_run_moves_downstream_products_aside(self):
        redo = self._run(since=time.time() + 60)       # everything predates this run
        self.assertEqual(list(redo), [self.flat])
        self.assertFalse(os.path.exists(self.sci_rss))   # a flat changed: all products redone
        self.assertTrue(os.path.exists(self.sci_bc))     # the science frame itself was fine
        self.assertFalse(os.path.exists(self.flat_bc))   # moved, then rebuilt by the callback
        self.assertTrue(os.listdir(os.path.join(self.d, 'stale')))
        self.assertTrue(os.path.exists(os.path.join(self.traces, 'LLAMAS_green_1_A_traces.pkl')))


if __name__ == '__main__':
    unittest.main()
