import unittest
from unittest.mock import patch

import torch

from operator_bench import softmax_warp_f32 as subject
from operator_bench.advanced_f32_check import _softmax_cases


class SoftmaxWarpInputTests(unittest.TestCase):
    def test_loads_existing_tensor_bytes(self):
        name, _, expected = next(iter(_softmax_cases()))
        with patch('torch.load', return_value=expected):
            actual, path = subject.archived(name, expected)
        self.assertEqual(path.name, name + '.pt')
        self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))

    def test_rejects_modified_dtype_shape_and_noncontiguous_input(self):
        expected = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        for bad in (expected + 1, expected.half(), expected.t(), (expected,)):
            with patch('torch.load', return_value=bad), self.assertRaises(ValueError):
                subject.archived('R02-random-2026', expected)

    def test_invalid_variant_rejected_before_cuda_load(self):
        with patch.object(subject, 'load_warp') as loader:
            with self.assertRaises(ValueError):
                subject.function('softmax_warp')
            loader.assert_not_called()


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, 'NVIDIA CUDA required')
class SoftmaxWarpCudaTests(unittest.TestCase):
    def test_all_registered_cases_and_lifetimes(self):
        report = subject.check('warp')
        self.assertEqual(report['cases'], 19)
        self.assertTrue(report['same_input_address_check'])
        self.assertTrue(report['output_lifetime_check'])

    def test_current_stream_extremes_and_tail_columns(self):
        module = subject.load_warp()
        with torch.cuda.stream(torch.cuda.Stream()):
            for n in (1, 3, 33, 4097, 16384):
                x = torch.rand(3, n, device='cuda')
                for block in (32, 256, 1024):
                    y = module.softmax_f32_warp(x, block)
                    torch.testing.assert_close(y, torch.softmax(x, -1), atol=1e-5, rtol=1e-5)
        torch.cuda.synchronize()

    def test_invalid_dtype_layout_shape_and_block(self):
        module = subject.load_warp()
        x = torch.rand(3, 33, device='cuda')
        for value, block in ((x.half(), 256), (x[:, ::2], 256), (x.flatten(), 256),
                             (x[:0], 256), (x, 96), (x, 16), (x, 2048)):
            with self.subTest(block=block), self.assertRaises(RuntimeError):
                module.softmax_f32_warp(value, block)


if __name__ == '__main__':
    unittest.main()
