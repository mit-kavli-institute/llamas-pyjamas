"""LSF-template profile extraction is centred on the sky-line peak (Sky.skyLineTemplate)."""

import unittest

import numpy as np

from llamas_pyjamas.Sky.skyLineTemplate import OFF, _line_profile


def _fibre(peak_pix, n=200, amp=2000.0, sig=1.4):
    x = np.arange(n, dtype=float)
    w = 5500.0 + 1.2 * x                                    # 1.2 A / px
    u = (x - peak_pix) / sig
    sky = 50.0 + amp * np.exp(-0.5 * u ** 2)
    resid = 0.03 * amp * u * np.exp(-0.5 * u ** 2)          # antisymmetric about the PEAK
    return w, sky + resid, sky, x                           # w, counts, refined sky, xshift


class TestLineProfileCentring(unittest.TestCase):

    def test_centred_on_peak_not_on_nominal_wavelength(self):
        # the nominal wavelength sits 1.3 px blueward of the peak (air value on a vacuum scale)
        w, c, s, x = _fibre(100.0)
        lam = w[100] - 1.3 * 1.2
        prof = _line_profile(w, c, s, x, lam)
        self.assertIsNotNone(prof)
        ok = np.isfinite(prof) & np.isfinite(prof[::-1])
        sym = prof + prof[::-1]                             # antisymmetric -> ~0
        self.assertLess(np.max(np.abs(sym[ok])), 0.2 * np.nanmax(np.abs(prof)))
        self.assertAlmostEqual(OFF[np.nanargmax(prof)], -OFF[np.nanargmin(prof)], delta=0.31)

    def test_faint_line_rejected(self):
        w, c, s, x = _fibre(100.0, amp=50.0)
        self.assertIsNone(_line_profile(w, c, s, x, w[100]))

    def test_line_outside_range(self):
        w, c, s, x = _fibre(100.0)
        self.assertIsNone(_line_profile(w, c, s, x, 9000.0))


if __name__ == '__main__':
    unittest.main()
