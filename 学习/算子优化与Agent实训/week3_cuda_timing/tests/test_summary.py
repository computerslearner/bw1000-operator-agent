import unittest
from week3_cuda_timing.src.summarize import outlier_fences


class OutlierTests(unittest.TestCase):
    def test_extreme_sample_is_flagged(self):
        low, high = outlier_fences(list(range(10)) + [100])
        self.assertEqual((low, high), (-5.0, 15.0))
        self.assertGreater(100, high)
        self.assertTrue(all(low <= x <= high for x in range(10)))

    def test_constant_samples_have_no_outliers(self):
        self.assertEqual(outlier_fences([3.0]*250), (3.0, 3.0))

    def test_invalid_samples_are_rejected(self):
        for values in [[], [1.0], [1.0, float('nan')]]:
            with self.assertRaises(ValueError):
                outlier_fences(values)
