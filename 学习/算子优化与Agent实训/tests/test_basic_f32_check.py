import unittest

from operator_bench.basic_f32_check import SHAPES


class BasicF32ContractTests(unittest.TestCase):
    def test_add_relu_uses_v2_shapes(self):
        self.assertEqual(SHAPES, (128, 31, 33, 1003, 1024, 4097, 65536, 1048576))


if __name__ == "__main__":
    unittest.main()
