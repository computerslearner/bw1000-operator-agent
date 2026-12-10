import unittest
import torch
from operator_bench.calibrate_weekly import (
    TOLERANCES, cases, measure, validate_call, reference, trusted, auxiliary,
    lifecycle, semantic_errors, analytic_expected, rounding_errors,
)


class WeeklyCalibrationTests(unittest.TestCase):
    def test_spec_starting_thresholds(self):
        self.assertEqual(TOLERANCES['OP02'], (1e-3, 1e-5))
        self.assertEqual(TOLERANCES['OP06'], (1e-4, 1e-4))
        self.assertEqual(TOLERANCES['OP07'], (1e-3, 1e-3))
        for task in ('OP03', 'OP04', 'OP05'):
            self.assertEqual(TOLERANCES[task], (1e-5, 1e-5))

    def test_multidimensional_error_and_near_zero(self):
        expected = torch.zeros(2, 3)
        actual = expected.clone(); actual[1, 2] = 1e-2
        r = measure(actual, expected, (1e-3, 1e-5))
        self.assertEqual(r['status'], 'numeric_fail')
        self.assertEqual(r['worst_position'], [1, 2])
        self.assertEqual(r['over_threshold_count'], 1)
        actual[1, 2] = 1e-4
        self.assertEqual(measure(actual, expected, (1e-3, 1e-5))['status'], 'provisional_pass')

    def test_reference_failure_has_own_status(self):
        r = measure(torch.zeros(1), torch.tensor([float('nan')]), (1e-3, 1e-3))
        self.assertEqual(r['status'], 'reference_error')

    def test_wrong_dtype_and_nonfinite_are_separate_gates(self):
        e = torch.ones(2, 3)
        self.assertEqual(measure(e.half(), e, (1e-3, 1e-3))['status'], 'interface_fail')
        self.assertEqual(measure(e * float('nan'), e, (1e-3, 1e-3))['status'], 'numeric_fail')

    def test_independent_reference_and_exact_input_protection(self):
        def mutate(x):
            y = x.sum(-1, keepdim=True);x[0, 0] = -0.;return y
        x = torch.zeros(2, 3)
        r, _, _ = validate_call(mutate, lambda x: x.sum(-1, keepdim=True), (x,), (1e-3, 1e-5))
        self.assertEqual(r['status'], 'interface_fail')
        self.assertFalse(torch.signbit(x[0, 0]).item())

    def test_runtime_error_is_preserved(self):
        def error(x): raise RuntimeError('controlled failure')
        r, _, _ = validate_call(error, lambda x: x.sum(-1, keepdim=True),
                                (torch.ones(2, 3),), (1e-3, 1e-5))
        self.assertEqual(r['status'], 'runtime_fail')

    def test_all_existing_case_sets_and_hand_checks(self):
        for task in TOLERANCES:
            cs = list(cases(task))
            self.assertEqual(len({c[0] for c in cs}), len(cs))
            hand = next(c for c in cs if analytic_expected(task, c[0]) is not None)
            expected = analytic_expected(task, hand[0])
            torch.testing.assert_close(reference(task)(*hand[2]), expected,
                                       atol=TOLERANCES[task][0], rtol=TOLERANCES[task][1])

    def test_trusted_and_auxiliary_keep_mixed_rounding_chain(self):
        for task in ('OP07', 'OP08'):
            for cid, _, args in cases(task):
                if cid.startswith('H'):
                    expected = reference(task)(*args)
                    self.assertEqual(trusted(task)(*args).dtype, torch.float16)
                    torch.testing.assert_close(trusted(task)(*args), expected, atol=1e-3, rtol=1e-3)
                    self.assertEqual(auxiliary(task, args).dtype, torch.float16)

    def test_mutant_semantics_detectable_on_preregistered_witness(self):
        for task in TOLERANCES:
            lookup = {cid: args for cid, _, args in cases(task)}
            for name, fn, cid in semantic_errors(task):
                with self.subTest(task=task, mutant=name):
                    r, _, _ = validate_call(fn, reference(task), lookup[cid], TOLERANCES[task])
                    self.assertIn(r['status'], ('numeric_fail', 'interface_fail'))

    def test_lifecycle_updates_same_addresses_and_preserves_old_output(self):
        args = (torch.ones(2, 3),)
        ref = lambda x: x.sum(-1, keepdim=True)
        self.assertEqual(lifecycle(ref, ref, args, (1e-3, 1e-5))['status'], 'provisional_pass')
        cache = []
        def stale(x):
            if not cache: cache.append(ref(x))
            return cache[0]
        self.assertEqual(lifecycle(stale, ref, args, (1e-3, 1e-5))['status'], 'numeric_fail')
        cache.clear()
        def overwrite(x):
            if not cache: cache.append(ref(x))
            else: cache[0].copy_(ref(x))
            return cache[0]
        self.assertEqual(lifecycle(overwrite, ref, args, (1e-3, 1e-5))['status'], 'interface_fail')

    def test_missing_rounding_can_pass_final_y_but_path_audit_fails(self):
        for task in ('OP07', 'OP08'):
            probes = rounding_errors(task)
            self.assertTrue(probes)
            for report, raw in probes:
                self.assertTrue(report['path_detected'])
                self.assertGreater(report['raw_intermediate_max_abs_error'], 0)
                self.assertEqual(raw['expected_stage'].dtype, torch.float16)
                self.assertEqual(raw['actual_stage'].dtype, torch.float32)
            if task == 'OP07':
                self.assertEqual(probes[0][0]['final_y']['status'], 'provisional_pass')

    def test_exact_hand_probe_has_finite_json_metrics(self):
        import json
        r = measure(torch.ones(2), torch.zeros(2), (0., 0.))
        self.assertEqual(r['status'], 'numeric_fail')
        json.dumps(r, allow_nan=False)


if __name__ == '__main__': unittest.main()
