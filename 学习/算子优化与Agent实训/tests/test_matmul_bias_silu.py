import unittest
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from operator_bench.advanced_f32_check import _mbs_cases, _check_mbs_case, _check_mbs_stages, check_f32
from operator_bench.advanced_f32_cuda import load_advanced_f32_cuda
from operator_bench.advanced_f32_reference import (
    ref_matmul_bias_silu, ref_matmul_bias_silu_stages, configure_cuda_precision,
)
from operator_bench.benchmark_f32 import _shape_label, _write_raw_csv


class MatMulBiasSiLUEvaluatorTests(unittest.TestCase):
    def test_bias_pairs_share_ab_and_missing_bias_or_silu_is_rejected(self):
        cases = {name: args for name, _, args in _mbs_cases()}
        zero, nonzero = cases['G02-zero_bias-2026'], cases['G02-nonzero_bias-2026']
        self.assertTrue(torch.equal(zero[0], nonzero[0]) and torch.equal(zero[1], nonzero[1]))
        self.assertTrue(torch.count_nonzero(zero[2]) == 0)
        with self.assertRaises(AssertionError):
            _check_mbs_case(lambda a, b, bias: ref_matmul_bias_silu(a, b, torch.zeros_like(bias)), nonzero, 'cpu')
        with self.assertRaises(AssertionError):
            _check_mbs_case(lambda a, b, bias: ref_matmul_bias_silu_stages(a, b, bias)[1], nonzero, 'cpu')
        self.assertEqual(_shape_label('matmul_bias_silu', 2), 'G06')

    def test_rounding_probes_detect_each_missing_rounding_point(self):
        cases = {name: args for name, _, args in _mbs_cases()}
        for case_id in ('H01-round_C', 'H02-round_D'):
            args = cases[case_id]
            stages = ref_matmul_bias_silu_stages(*args)
            hand_c = torch.tensor([[1.]], dtype=torch.float16) if case_id == 'H01-round_C' else (
                torch.tensor([[1., 2048.]], dtype=torch.float16))
            hand_d = torch.zeros_like(hand_c) if case_id == 'H01-round_C' else hand_c
            torch.testing.assert_close(stages[0], hand_c, atol=0, rtol=0)
            torch.testing.assert_close(stages[1], hand_d, atol=0, rtol=0)
            self.assertEqual(_check_mbs_stages(stages, args, 'cpu', strict=True)['status'], 'provisional_pass')
            a, b, bias = args
            p = a.float() @ b.float()
            bad = (p.half(), (p + bias.float()).half(), stages[2]) if case_id == 'H01-round_C' else (
                stages[0], (stages[0].float() + bias.float()), stages[2])
            with self.assertRaises(AssertionError):
                _check_mbs_stages(bad, args, 'cpu', strict=True)

    def test_input_protection_and_half_output_contract(self):
        args = next(args for name, _, args in _mbs_cases() if name == 'G01-random-2026')
        def changes_bias(a, b, bias):
            bias.zero_()
            return ref_matmul_bias_silu(a, b, bias)
        with self.assertRaisesRegex(AssertionError, 'input modified'):
            _check_mbs_case(changes_bias, args, 'cpu')
        with self.assertRaisesRegex(AssertionError, 'dtype'):
            _check_mbs_case(lambda *inputs: ref_matmul_bias_silu(*inputs).float(), args, 'cpu')

    def test_csv_preserves_numeric_version_and_stage_identity(self):
        timing = {'event': {'samples_us': [1., 2.]},
                  'wall': {'group_mean_us': [3.], 'group_total_us': [150.]}}
        rounds = [dict(round_id=0, candidate=timing, reference=timing)]
        with TemporaryDirectory() as directory:
            for task, profile, task_id in [('matmul_bias_silu', 'F16-RND-v1', 'OP07'),
                                            ('layer_norm', 'F32-v1', 'OP05')]:
                path = Path(directory) / (task + '.csv')
                report = dict(run_id='fixture', task=task, task_id=task_id, numeric_profile=profile,
                              shape_id='fixture', seed=2026, candidate_id='fixture', device='fixture',
                              spec_version='weekly-v2.0', timing_protocol_id='fixture')
                _write_raw_csv(path, report, [('bias_to_D', rounds)], phase_column=True)
                with path.open(encoding='utf-8', newline='') as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 6)
                self.assertTrue(all(row['numeric_profile'] == profile and row['phase'] == 'bias_to_D' for row in rows))
                self.assertTrue(all(profile in row['tolerance_version'] for row in rows))


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, 'NVIDIA CUDA required')
class MatMulBiasSiLUCudaTests(unittest.TestCase):
    def test_full_spec_rounding_stages_and_lifecycle(self):
        report = check_f32(task='matmul_bias_silu')
        self.assertEqual(report['cases'], 11)
        self.assertEqual(report['numeric_profile'], 'F16-RND-v1')
        self.assertTrue(report['same_input_address_check'] and report['output_lifetime_check'])
        self.assertEqual(len(report['rounding_probe_results']), 2)

    def test_current_stream_component_calls_and_invalid_inputs(self):
        configure_cuda_precision()
        module = load_advanced_f32_cuda()
        args = next(args for name, _, args in _mbs_cases() if name == 'G02-random-2026')
        with torch.cuda.stream(torch.cuda.Stream()):
            a, b, bias = (t.cuda() for t in args)
            for block in (32, 1024):
                c = module.mbs_matmul(a, b, block)
                d = module.mbs_bias(c, bias, block)
                y = module.mbs_silu(d, block)
                torch.testing.assert_close(y, module.matmul_bias_silu(a, b, bias, block), atol=1e-3, rtol=1e-3)
                torch.testing.assert_close(y, ref_matmul_bias_silu(a, b, bias), atol=1e-3, rtol=1e-3)
        torch.cuda.synchronize()
        for x, weight, beta, block in ((a.float(), b, bias, 256), (a, b.float(), bias, 256),
                (a, b, bias.float(), 256), (a[:, ::2], b, bias, 256), (a, b[:-1], bias, 256),
                (a, b, bias[:-1], 256), (a[:0], b, bias, 256), (a, b, bias, 96)):
            with self.assertRaises(RuntimeError):
                module.matmul_bias_silu(x, weight, beta, block)
        for call in (lambda: module.mbs_matmul(a, b[:-1], 256),
                     lambda: module.mbs_bias(c, bias[:-1], 256),
                     lambda: module.mbs_silu(d.float(), 256)):
            with self.assertRaises(RuntimeError):
                call()


if __name__ == '__main__':
    unittest.main()
