import unittest

import torch

from operator_bench.calibrate_add_relu_f32 import (
    ATOL, RTOL, calibration_cases, check_lifecycle, diagnose_call,
)


def correct(a, b):
    return torch.relu(a + b)


class AddReluCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.a = torch.tensor([1.0, -1.0, 0.0, 0.25])
        self.b = torch.tensor([-2.0, 2.0, 0.0, 0.5])

    def test_threshold_remains_spec_starting_value(self):
        self.assertEqual((ATOL, RTOL), (1e-6, 1e-6))

    def test_correct_result_and_near_zero_absolute_tolerance(self):
        def near_zero(a, b):
            y = correct(a, b)
            y[2] = 5e-7
            return y
        report = diagnose_call(near_zero, self.a, self.b)
        self.assertEqual(report['status'], 'provisional_pass')
        self.assertEqual(report['error_metrics']['exceed_count'], 0)
        self.assertEqual(report['error_metrics']['worst_index'], [2])

    def test_numeric_failure_records_location_and_values(self):
        def wrong(a, b):
            y = correct(a, b)
            y[2] = 1e-4
            return y
        report = diagnose_call(wrong, self.a, self.b)
        self.assertEqual(report['status'], 'numeric_fail')
        self.assertEqual(report['error_metrics']['exceed_count'], 1)
        self.assertEqual(report['error_metrics']['expected_at_worst'], 0.0)
        self.assertEqual(report['error_metrics']['worst_index'], [2])

    def test_invalid_reference_is_not_candidate_failure(self):
        self.a[0] = float('nan')
        report = diagnose_call(correct, self.a, self.b)
        self.assertEqual(report['status'], 'reference_error')

    def test_dtype_shape_contiguity_and_finiteness_are_gates(self):
        def strided(a, b):
            storage = torch.empty((a.numel(), 2))
            storage[:, 0] = correct(a, b)
            return storage[:, 0]
        for fn in [lambda a, b: correct(a, b).half(),
                   lambda a, b: correct(a, b).reshape(1, -1), strided,
                   lambda a, b: torch.full_like(a, float('nan'))]:
            with self.subTest(fn=fn):
                self.assertEqual(diagnose_call(fn, self.a, self.b)['status'],
                                 'interface_fail')

    def test_input_change_including_signed_zero_is_rejected(self):
        def mutate(a, b):
            y = correct(a, b)
            a[2] = -0.0
            return y
        self.assertEqual(diagnose_call(mutate, self.a, self.b)['status'],
                         'interface_fail')
        self.assertFalse(torch.signbit(self.a[2]).item())

    def test_input_output_alias_is_rejected_without_input_mutation(self):
        a, b = torch.ones(4), torch.zeros(4)
        self.assertEqual(diagnose_call(lambda a, b: a, a, b)['status'],
                         'interface_fail')

    def test_same_address_update_rejects_stale_result(self):
        cache = []
        def stale(a, b):
            if not cache:
                cache.append(correct(a, b))
            return cache[0]
        self.assertEqual(check_lifecycle(stale)['status'], 'numeric_fail')

    def test_retained_output_cannot_be_overwritten(self):
        cache = []
        def reuse(a, b):
            y = correct(a, b)
            if not cache:
                cache.append(y)
            else:
                cache[0].copy_(y)
            return cache[0]
        report = check_lifecycle(reuse)
        self.assertEqual(report['status'], 'interface_fail')
        self.assertIn('overwritten', report['reason'])
        self.assertEqual(check_lifecycle(correct)['status'], 'provisional_pass')

    def test_cases_have_both_seeds_and_positive_tail_witness(self):
        cases = list(calibration_cases())
        ordinary = [c for c in cases if c['pattern'] == 'ordinary']
        self.assertEqual(len(ordinary), 16)
        self.assertEqual({c['seed'] for c in ordinary}, {2026, 2027})
        self.assertEqual(len({c['case_id'] for c in cases}), len(cases))
        tail = next(c for c in cases if c['pattern'] == 'tail_only')
        y = correct(*tail['inputs'])
        self.assertEqual(torch.count_nonzero(y).item(), 1)
        self.assertEqual(y[-1].item(), 1.0)


if __name__ == '__main__':
    unittest.main()
