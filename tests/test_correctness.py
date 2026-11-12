import unittest
import torch

from runner.correctness import CorrectnessError, check_result


class CorrectnessTests(unittest.TestCase):
    def setUp(self):
        self.a = torch.ones(1003)
        self.b = torch.full_like(self.a, 2.)
        self.old = (self.a.clone(), self.b.clone())
        self.expected = torch.full_like(self.a, 3.)

    def check(self, y):
        return check_result(self.a, self.b, *self.old, y, self.expected,
                            rtol=1e-5, atol=1e-6)

    def test_accepts_full_correct_output(self):
        self.assertEqual(self.check(self.expected.clone())["status"], "passed")

    def test_rejects_tail_unwritten_wrong_dtype_and_wrong_shape(self):
        tail = self.expected.clone()
        tail[768:] = float("nan")
        for y, reason in [(tail, "nonfinite_output"),
                          (self.expected.half(), "dtype"),
                          (self.expected[:-1], "shape"),
                          (torch.zeros_like(self.expected), "numerical")]:
            with self.subTest(reason=reason):
                with self.assertRaises(CorrectnessError) as ctx:
                    self.check(y)
                self.assertEqual(ctx.exception.reason, reason)

    def test_rejects_input_mutation_even_if_output_is_correct(self):
        self.a[0] = 99.
        with self.assertRaises(CorrectnessError) as ctx:
            self.check(self.expected.clone())
        self.assertEqual(ctx.exception.reason, "input_modified")


if __name__ == "__main__":
    unittest.main()
