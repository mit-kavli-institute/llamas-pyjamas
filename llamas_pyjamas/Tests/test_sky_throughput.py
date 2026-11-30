"""Per-fibre C(lambda) throughput for the base sky model and its sanity checks (Sky.skyThroughput)."""

import types
import unittest

import numpy as np

from llamas_pyjamas.Sky.skyThroughput import (attach_throughput_vectors, check_camera,
                                              fibre_throughput)

N, NX = 60, 400
KEY = ('blue', '4', 'B')
META = [{'channel': 'blue', 'bench': '4', 'side': 'B'}]


def _shape():
    """Throughput shape with an 'edge' whose depth changes along the slit (deep at the ends)."""
    x = np.arange(NX)
    u = np.abs(np.linspace(-1, 1, N))[:, None]           # 0 mid-slit, 1 at the ends
    edge = 1.0 - (0.2 + 0.6 * u) * np.exp(-0.5 * ((x - 300) / 6.0) ** 2)
    return edge


def _camera(k=1.15, seed=0):
    rng = np.random.default_rng(seed)
    tp = 1.0 + 0.1 * rng.standard_normal(N)
    C = (tp * k)[:, None] * _shape()
    ext = types.SimpleNamespace(counts=np.ones((N, NX)), relative_throughput=tp.copy(),
                                dead_fibers=[])
    return ext, tp, C


class TestCheckCamera(unittest.TestCase):

    def test_good_camera(self):
        _, tp, C = _camera()
        chk = check_camera(C, tp)
        self.assertTrue(chk['camera_ok'])
        self.assertEqual(chk['n_bad'], 0)
        self.assertAlmostEqual(chk['k'], 1.15, delta=0.03)

    def test_bad_fibres_flagged(self):
        _, tp, C = _camera()
        C[3] = np.nan                     # no correction
        C[7] *= 2.0                       # throughput disagrees with the fibre's scalar
        C[11, 100:200] = -1.0             # non-positive samples in the central columns
        chk = check_camera(C, tp)
        self.assertTrue(chk['camera_ok'])
        self.assertEqual(set(np.where(~chk['fibre_ok'])[0]), {3, 7, 11})

    def test_too_many_bad_fibres_fails_camera(self):
        _, tp, C = _camera()
        C[:20] = np.nan
        chk = check_camera(C, tp)
        self.assertFalse(chk['camera_ok'])

    def test_camera_scale_out_of_range_fails(self):
        _, tp, C = _camera(k=3.0)
        self.assertFalse(check_camera(C, tp)['camera_ok'])

    def test_reference_night_shape_check(self):
        _, tp, C = _camera()
        self.assertTrue(check_camera(C, tp, reference_rows=C * 1.07)['camera_ok'])  # scale only
        x = np.arange(NX)
        ref = C * (1.0 + 0.6 * (x - 200) / 200.0)[None, :]   # a tilt in wavelength: new shape
        chk = check_camera(C, tp, reference_rows=ref)
        self.assertFalse(chk['camera_ok'])
        self.assertTrue(any('reference' in r for r in chk['reasons']))


class TestAttach(unittest.TestCase):

    def test_vector_attached(self):
        ext, tp, C = _camera()
        rep = attach_throughput_vectors([ext], META, {KEY: (np.arange(N), C)})
        self.assertEqual(rep[KEY]['mode'], 'vector')
        cen = slice(int(0.1 * NX), int(0.9 * NX))
        expect = C[5] / np.median(C[5, cen]) * tp[5] * rep[KEY]['k']
        np.testing.assert_allclose(fibre_throughput(ext, 5), expect, rtol=1e-5)

    def test_level_comes_from_scalar_throughput(self):
        # A lamp-pattern error in C's level must not reach the model: only its shape is used.
        ext, tp, C = _camera()
        C2 = C.copy()
        C2[10] *= 1.15                    # C's level wrong by 15% for one fibre (shape intact)
        attach_throughput_vectors([ext], META, {KEY: (np.arange(N), C)})
        v1 = fibre_throughput(ext, 10).copy()
        attach_throughput_vectors([ext], META, {KEY: (np.arange(N), C2)})
        np.testing.assert_allclose(fibre_throughput(ext, 10), v1, rtol=1e-3)

    def test_fallback_fibre_is_scalar_times_k(self):
        ext, tp, C = _camera()
        C[9] = np.nan
        rep = attach_throughput_vectors([ext], META, {KEY: (np.arange(N), C)})
        self.assertEqual(rep[KEY]['n_fallback'], 1)
        np.testing.assert_allclose(fibre_throughput(ext, 9), tp[9] * rep[KEY]['k'], rtol=1e-6)

    def test_failed_camera_keeps_scalar(self):
        ext, tp, C = _camera()
        C[:30] = np.nan
        rep = attach_throughput_vectors([ext], META, {KEY: (np.arange(N), C)})
        self.assertEqual(rep[KEY]['mode'], 'scalar')
        self.assertIsNone(ext.throughput_vector)
        self.assertAlmostEqual(fibre_throughput(ext, 4), tp[4])

    def test_column_mismatch_keeps_scalar(self):
        ext, tp, C = _camera()
        rep = attach_throughput_vectors([ext], META, {KEY: (np.arange(N), C[:, :300])})
        self.assertEqual(rep[KEY]['mode'], 'scalar')

    def test_missing_camera_keeps_scalar(self):
        ext, _, C = _camera()
        rep = attach_throughput_vectors([ext], META, {('blue', '1', 'A'): (np.arange(N), C)})
        self.assertEqual(rep[KEY]['mode'], 'scalar')

    def test_dead_fibre_mapping(self):
        ext, tp, C = _camera()
        # physical fibre 2 is dead: the extraction has N-1 rows for physical 0,1,3,4,...
        live = np.delete(np.arange(N), 2)
        ext.counts = np.ones((N - 1, NX))
        ext.relative_throughput = tp[live]
        ext.dead_fibers = [2]
        rep = attach_throughput_vectors([ext], META, {KEY: (np.arange(N), C)})
        cen = slice(int(0.1 * NX), int(0.9 * NX))
        expect = C[3] / np.median(C[3, cen]) * tp[3] * rep[KEY]['k']   # row 2 = physical 3
        np.testing.assert_allclose(fibre_throughput(ext, 2), expect, rtol=1e-5)


class TestModelPrinciple(unittest.TestCase):
    """Why the vector throughput is needed: one sky spectrum seen through slit-dependent edges."""

    def test_vector_removes_slit_end_residual(self):
        ext, tp, C = _camera()
        S = 50.0 + 10.0 * np.sin(np.arange(NX) / 15.0)          # the sky spectrum
        counts = C * S                                            # what each fibre records
        # scalar: model B from counts / (tp*k); subtract B*tp*k; flat-field by C
        kk = np.median(np.median(C, axis=1) / tp)
        B_s = np.median(counts / (tp * kk)[:, None], axis=0)
        res_s = (counts - B_s * (tp * kk)[:, None]) / C
        # vector: model B from counts / C; residual counts / C - B
        B_v = np.median(counts / C, axis=0)
        res_v = counts / C - B_v
        self.assertGreater(np.abs(res_s[[0, -1], 300]).min(), 2.0)   # ends over-subtracted
        self.assertTrue(np.all(res_s[[0, -1], 300] < 0))
        self.assertLess(np.abs(res_v).max(), 1e-9)


if __name__ == '__main__':
    unittest.main()
