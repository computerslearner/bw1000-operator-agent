import unittest

from operator_bench.basic_reduce_f32_check import SHAPES


class ReduceF32ContractTests(unittest.TestCase):
    def test_reduce_sum_uses_v2_shapes(self):
        self.assertEqual(len(SHAPES), 8)
        self.assertEqual(SHAPES[4], (1, 4097))
        self.assertEqual(SHAPES[5], (128, 4097))


if __name__ == "__main__":
    unittest.main()
