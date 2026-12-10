import unittest

import torch

from operator_bench.advanced_f32_check import _rrn_cases, _check_rrn_case, _check_rrn_stages, check_f32
from operator_bench.advanced_f32_reference import (
    ref_residual_rms_norm, ref_residual_rms_norm_stages, configure_cuda_precision,
)
from operator_bench.advanced_f32_cuda import load_advanced_f32_cuda
from operator_bench.benchmark_f32 import _shape_label


class ResidualRMSNormEvaluatorTests(unittest.TestCase):
    def test_residual_pairs_share_x_gamma_and_detect_missing_residual(self):
        cases = {name: args for name, _, args in _rrn_cases()}
        zero, nonzero = cases['R02-zero_residual-2026'], cases['R02-nonzero_residual-2026']
        self.assertTrue(torch.equal(zero[0], nonzero[0]) and torch.equal(zero[2], nonzero[2]))
        self.assertEqual(int(torch.count_nonzero(zero[1])), 0)
        with self.assertRaises(AssertionError):
            _check_rrn_case(lambda x, r, g: ref_residual_rms_norm(x, torch.zeros_like(r), g), nonzero, 'cpu')
        self.assertEqual(_shape_label('residual_rms_norm', 2), 'R06')

    def test_rounding_probe_detects_wrong_u_and_wrong_dtype(self):
        args = next(args for name, _, args in _rrn_cases() if name == 'H01-round_U')
        u, y = ref_residual_rms_norm_stages(*args)
        self.assertEqual(u[0, 0].item(), 2048.)
        self.assertEqual(u[0, 1].item(), 1.)
        _check_rrn_stages((u, y), args, 'cpu', strict=True)
        wrong_u = u.clone()
        wrong_u[0, 0] = 2050.
        with self.assertRaises(AssertionError):
            _check_rrn_stages((wrong_u, y), args, 'cpu', strict=True)
        with self.assertRaisesRegex(AssertionError, 'dtype'):
            _check_rrn_stages((args[0].float() + args[1].float(), y), args, 'cpu', strict=True)

    def test_epsilon_gamma_input_protection_and_half_output(self):
        args = next(args for name, _, args in _rrn_cases() if name == 'R02-near_zero')
        def no_epsilon(x, r, g):
            u = (x.float() + r.float()).half().float()
            return (u * torch.rsqrt((u * u).mean(-1, keepdim=True)) * g.float()).half()
        for wrong in (no_epsilon, lambda x, r, g: ref_residual_rms_norm(x, r, torch.ones_like(g)),
                      lambda x, r, g: ref_residual_rms_norm(x, r, g).float()):
            with self.assertRaises(AssertionError):
                _check_rrn_case(wrong, args, 'cpu')
        def changes_residual(x, r, g):
            r.add_(.5)
            return ref_residual_rms_norm(x, r, g)
        with self.assertRaisesRegex(AssertionError, 'input modified'):
            _check_rrn_case(changes_residual, args, 'cpu')


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, 'NVIDIA CUDA required')
class ResidualRMSNormCudaTests(unittest.TestCase):
    def test_spec_stages_and_same_address_lifecycle(self):
        report = check_f32(task='residual_rms_norm')
        self.assertEqual(report['cases'], 11)
        self.assertEqual(report['numeric_profile'], 'F16-RND-v1')
        self.assertTrue(report['same_input_address_check'] and report['output_lifetime_check'])
        self.assertEqual(len(report['rounding_probe_results']), 1)

    def test_current_stream_components_blocks_and_invalid_inputs(self):
        configure_cuda_precision()
        module = load_advanced_f32_cuda()
        args = next(args for name, _, args in _rrn_cases() if name == 'R02-random-2026')
        with torch.cuda.stream(torch.cuda.Stream()):
            x, r, g = (t.cuda() for t in args)
            for block in (32, 1024):
                u = module.rrn_add(x, r, block)
                y = module.rrn_norm(u, g, block)
                torch.testing.assert_close(y, module.residual_rms_norm(x, r, g, block), atol=1e-3, rtol=1e-3)
                torch.testing.assert_close(y, ref_residual_rms_norm(x, r, g), atol=1e-3, rtol=1e-3)
        torch.cuda.synchronize()
        for a, residual, gamma, block in ((x.float(), r, g, 256), (x, r.float(), g, 256),
                (x, r, g.float(), 256), (x[:, ::2], r, g, 256), (x, r[:, :-1], g, 256),
                (x, r, g[:-1], 256), (x[:0], r[:0], g, 256), (x, r, g, 96)):
            with self.assertRaises(RuntimeError):
                module.residual_rms_norm(a, residual, gamma, block)
        for call in (lambda: module.rrn_add(x, r[:, :-1], 256),
                     lambda: module.rrn_norm(u, g[:-1], 256),
                     lambda: module.rrn_norm(u.float(), g, 256)):
            with self.assertRaises(RuntimeError):
                call()


if __name__ == '__main__':
    unittest.main()
