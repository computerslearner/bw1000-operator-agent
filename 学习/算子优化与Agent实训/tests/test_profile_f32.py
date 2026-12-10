import unittest
from unittest.mock import patch

import torch

from exercises.profile_one import load_matmul_f32_profile_inputs
from operator_bench.advanced_f32_check import _inputs, MATMUL_SHAPES


class MatMulProfileInputTests(unittest.TestCase):
    def test_loads_actual_archived_rectangular_inputs(self):
        saved = _inputs('matmul_f32', MATMUL_SHAPES[6], 2026, 'cpu')
        with patch('torch.load', return_value=saved):
            args, path = load_matmul_f32_profile_inputs(6, 2026)
        self.assertEqual(tuple(args[0].shape), (127, 257))
        self.assertEqual(tuple(args[1].shape), (257, 129))
        self.assertEqual(path.name, 'G07-random-2026.pt')
        self.assertTrue(all(t.dtype == torch.float32 and t.device.type == 'cpu' for t in args))

    def test_rejects_changed_data_dtype_or_shape(self):
        args = _inputs('matmul_f32', MATMUL_SHAPES[5], 2026, 'cpu')
        changed = (args[0].clone(), args[1].clone())
        changed[0][0, 0] += 1
        for bad in (changed, (args[0].half(), args[1]),
                    (args[0], args[1].T.contiguous())):
            with self.subTest(shapes=[t.shape for t in bad]), patch('torch.load', return_value=bad):
                with self.assertRaises(ValueError):
                    load_matmul_f32_profile_inputs(5, 2026)

    def test_invalid_case_does_not_load_data(self):
        with patch('torch.load') as loader:
            for shape_id, seed in ((-1, 2026), (8, 2026), (5, 17)):
                with self.assertRaises(ValueError):
                    load_matmul_f32_profile_inputs(shape_id, seed)
            loader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
