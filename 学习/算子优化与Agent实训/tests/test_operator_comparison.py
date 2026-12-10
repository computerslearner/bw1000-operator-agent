import math
import unittest

from exercises.operator_comparison import CASES, VARIANTS, extract_metrics, work_items


class OperatorComparisonTests(unittest.TestCase):
    def report(self):
        timing = dict(event_ms=0.004, latency_ms=0.006,
                      event_groups_ms=[0.004] * 5, wall_groups_ms=[0.006] * 5,
                      warmup=10, repeats=50, groups=5)
        return dict(status='ok', correct=True, candidate_timing=timing,
                    reference_timing=timing.copy())

    def test_every_basic_task_has_eight_shapes_and_real_multioutput_matmul(self):
        for task in ('add_relu', 'reduce_sum', 'softmax', 'rmsnorm', 'matmul'):
            self.assertGreaterEqual(len(CASES[task]), 8)
        self.assertIn(('tuned16-b128', 'matmul_tiled', 128, 16), VARIANTS['matmul'])

    def test_failed_or_nonfinite_report_never_enters_ranking(self):
        for changed in (dict(status='error'), dict(correct=False)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                extract_metrics({**self.report(), **changed})
        for bad in (math.nan, math.inf, 0.0, -1.0):
            report = self.report()
            report['candidate_timing']['event_groups_ms'] = [bad] * 5
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                extract_metrics(report)

    def test_wrong_protocol_or_missing_groups_is_rejected(self):
        report = self.report()
        report['candidate_timing']['repeats'] = 1
        with self.assertRaises(ValueError):
            extract_metrics(report)
        report = self.report()
        report['reference_timing']['wall_groups_ms'] = [0.006]
        with self.assertRaises(ValueError):
            extract_metrics(report)

    def test_units_and_round_order(self):
        self.assertAlmostEqual(extract_metrics(self.report())['event_us'], 4.0)
        items = work_items(['softmax'], rounds=2, shape_index=2)
        self.assertEqual([item['variant'] for item in items],
                         ['baseline', 'warp', 'warp', 'baseline'])
        self.assertEqual([item['shape'] for item in items], [(128, 1024)] * 4)


if __name__ == '__main__':
    unittest.main()
