"""Numerical limits of the experimental two-channel FP32 row reduction."""
import unittest

import numpy as np

from optimization.hip_forge_reduction import wave_sum
from optimization.hip_geometry_routing import group_shapes
from optimization.hip_safe_baseline import build_safe_portfolio
from optimization.hip_v7_preflight import preflight_hip_variant_v7


def split(x):
    bias = np.float32(6144)
    high = (x + bias) - bias
    return high, x - high


def pairwise(x):
    """Balanced merges with the same precision as each channel on the device."""
    while x.shape[1] > 1:
        if x.shape[1] & 1:
            x = np.pad(x, ((0, 0), (0, 1)))
        x = x[:, ::2] + x[:, 1::2]
    return x[:, 0]


class BoundedSum(unittest.TestCase):
    def test_fp16_lattice_and_domain(self):
        values = np.arange(65536, dtype=np.uint16).view(np.float16)
        x = values[np.isfinite(values) & (np.abs(values) <= 1)].astype(np.float32)
        self.assertEqual(x.size, 30722)
        high, low = split(x)
        np.testing.assert_array_equal(high.astype(np.float64) + low, x)
        np.testing.assert_array_equal(high * 2048, np.rint(high * 2048))
        np.testing.assert_array_equal(low * 2**24, np.rint(low * 2**24))
        self.assertLessEqual(np.abs(low).max(), 2**-12)
        self.assertEqual(int(np.abs(high).max() * 2048) * 8192, 2**24)

    def test_long_cancellation_is_tolerance_limited(self):
        # The last row deliberately loses one residual unit in a large subtree.
        # Do not turn "within tolerance" into a claim of correctly rounded sums.
        for n in (1, 259, 1003, 4097, 8191, 8192):
            a = np.zeros((5, n), dtype=np.float16)
            a[0] = 1
            a[1, -1] = 0.75
            a[2, ::2], a[2, 1::2] = 1, -1
            a[3, :n//4], a[3, n//4:3*n//4], a[3, 3*n//4:] = 1, 2**-24, -1
            a[4, :n//4], a[4, n//4:], a[4, -1] = -3 * 2**-12, 2**-12, 2**-24
            exact = a.sum(axis=1, dtype=np.float64)
            high, low = split(a.astype(np.float32))
            got = pairwise(high) + pairwise(low)
            np.testing.assert_allclose(got, exact, atol=1e-5, rtol=1e-6)
            if n == 8192:
                self.assertAlmostEqual(abs(got[-1] - exact[-1]), 2**-24, places=12)
                self.assertGreater(abs(pairwise(a.astype(np.float32))[3] - exact[3]), 1e-5)

    def test_preflight_and_fallback(self):
        p = build_safe_portfolio("reduce_sum_v1")
        for group, shapes in group_shapes(p).items():
            for threads, rows, vec in ((64, 8, 1), (128, 1, 2), (256, 1, 8)):
                knobs = dict(threads_per_row=threads, rows_per_block=rows, vec_width=vec)
                kw = dict(rid=group, turn=1, attempt=0, parent="A")
                control = wave_sum(**kw, knobs=dict(knobs, accum_mode="compensated_fp32"))
                trial = wave_sum(**kw, knobs=dict(knobs, accum_mode="bounded_split_fp32"))
                self.assertEqual(control.launch_spec.block, trial.launch_spec.block)
                self.assertNotIn("bounded_row", control.hip_source)
                self.assertNotIn("double", trial.hip_source)
                self.assertIn("fp32_bits - bucket_bits", trial.hip_source)
                self.assertIn("else add(other_high)", trial.hip_source)
                self.assertIn("low += (high - (sum - z)) + (b - z)", trial.hip_source)
                self.assertTrue(preflight_hip_variant_v7(p.abi, trial, shapes).passed)
