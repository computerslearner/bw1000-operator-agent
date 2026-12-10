import unittest
from unittest.mock import patch

import torch

from week2_cuda_timing.src.benchmark import percentile, validate


class BenchmarkTests(unittest.TestCase):
    def test_p90_uses_linear_interpolation(self):
        self.assertAlmostEqual(percentile([10, 1, 3, 2, 9, 8, 6, 4, 7, 5], 0.9), 9.1)
        self.assertEqual(percentile([7], 0.9), 7)

    def test_empty_or_invalid_quantiles_are_rejected(self):
        for values, q in [([], 0.9), ([1, 2], -0.1), ([1, 2], 1.1)]:
            with self.subTest(values=values, q=q), self.assertRaises(ValueError):
                percentile(values, q)

    def test_wrong_answer_is_rejected(self):
        x = torch.tensor([-2.0, 0.0, 3.0])
        with patch.object(torch.cuda, 'synchronize'), self.assertRaises(AssertionError):
            validate(lambda: torch.zeros_like(x), lambda: torch.relu(x), x)

    def test_in_place_relu_is_rejected(self):
        x = torch.tensor([-2.0, 0.0, 3.0])
        with patch.object(torch.cuda, 'synchronize'), self.assertRaises(AssertionError):
            validate(lambda: x.clamp_min_(0), lambda: torch.relu(x), x)


if __name__ == '__main__':
    unittest.main()
