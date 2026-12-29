import unittest
import numpy as np

from scripts.diagnose_qwen_reduce import stages, wave


class AttributionTests(unittest.TestCase):
    def test_high_bit_first(self):
        values = np.zeros((1, 64), dtype=np.float32)
        values[0, [0, 1, 32]] = [2**24, 1, -(2**24)]
        self.assertEqual(wave(values)[0], 1)

    def test_full_block_accounting(self):
        values = np.ones((2, 8192), dtype=np.float16)
        values[1, -1] = .25
        for method in (False, True):
            for stage in stages(values, method).values():
                np.testing.assert_array_equal(stage, [8192., 8191.25])
