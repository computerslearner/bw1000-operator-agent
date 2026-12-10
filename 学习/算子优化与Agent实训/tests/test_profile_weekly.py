import unittest
from unittest.mock import patch

import torch

from exercises import profile_weekly
from operator_bench.advanced_f32_check import SHAPES, _inputs


class WeeklyProfileInputTests(unittest.TestCase):
    def test_archived_softmax_tensor_and_parameter_tuples(self):
        for task, index in [('softmax_f32', 5), ('rmsnorm_f32', 5),
                            ('layer_norm', 2), ('matmul_bias_silu', 2),
                            ('residual_rms_norm', 2)]:
            expected = _inputs(task, SHAPES[task][index], 2026, 'cpu')
            saved = expected[0] if task == 'softmax_f32' else expected
            with self.subTest(task=task), patch('torch.load', return_value=saved):
                actual, path, label = profile_weekly.load_inputs(task, index, 2026)
                self.assertEqual(label, 'G06' if task == 'matmul_bias_silu' else
                                 'R04' if task == 'layer_norm' else 'R06')
                self.assertEqual(path.name, label + '-random-2026.pt')
                self.assertTrue(all(torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                                    for a, b in zip(actual, expected)))

    def test_rejects_tampered_parameter_missing_parameter_and_dtype(self):
        expected = _inputs('layer_norm', SHAPES['layer_norm'][1], 2026, 'cpu')
        changed = tuple(t.clone() for t in expected)
        changed[2][0] += .125
        for bad in [changed, expected[:2], tuple(t.half() for t in expected)]:
            with self.subTest(bad=len(bad)), patch('torch.load', return_value=bad):
                with self.assertRaises(ValueError):
                    profile_weekly.load_inputs('layer_norm', 1, 2026)

    def test_invalid_task_shape_and_seed_fail_before_read(self):
        with patch('torch.load') as loader:
            for task, index, seed in [('softmax', 0, 2026), ('layer_norm', 3, 2026),
                                      ('softmax_f32', -1, 2026), ('softmax_f32', 0, 17)]:
                with self.assertRaises(ValueError):
                    profile_weekly.load_inputs(task, index, seed)
            loader.assert_not_called()

    def test_add_relu_requires_matching_saved_pair(self):
        from operator_bench.basic_f32_check import _inputs as make
        expected = make(1048576, 2026, 'cpu')
        with patch('torch.load', return_value=expected):
            actual, path, label = profile_weekly.load_inputs('add_relu_f32', 7, 2026)
        self.assertEqual(label, 'A08')
        self.assertEqual(len(actual), 2)


if __name__ == '__main__':
    unittest.main()
