import unittest

import torch

from exercises.run_timing import validate_candidate


class TimingCorrectnessGateTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([-2.0, 0.0, 3.0])
        self.before = self.x.clone()

    def test_correct_relu_passes(self):
        validate_candidate(lambda: torch.relu(self.x), self.x, self.before)

    def test_wrong_values_are_rejected(self):
        with self.assertRaises(AssertionError):
            validate_candidate(lambda: torch.zeros_like(self.x), self.x, self.before)

    def test_wrong_shape_is_rejected(self):
        with self.assertRaises(AssertionError):
            validate_candidate(lambda: torch.relu(self.x).reshape(1, 3), self.x, self.before)

    def test_wrong_dtype_is_rejected(self):
        with self.assertRaises(AssertionError):
            validate_candidate(lambda: torch.relu(self.x).double(), self.x, self.before)

    def test_correct_values_with_input_mutation_are_rejected(self):
        with self.assertRaises(AssertionError):
            validate_candidate(lambda: self.x.clamp_min_(0), self.x, self.before)


if __name__ == '__main__':
    unittest.main()
