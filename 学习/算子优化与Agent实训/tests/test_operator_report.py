import json
from pathlib import Path
import tempfile
import unittest

from exercises.operator_report import aggregate, geometric, percentile


class OperatorReportTests(unittest.TestCase):
    def populate(self, root, warp_time=5.0, failed_warp=False):
        (root / 'raw').mkdir()
        for variant, time_us in (('baseline', 6.0), ('warp', warp_time)):
            for index in range(1, 4):
                stem = f'{variant}-{index}'
                timing = dict(event_ms=time_us / 1000, latency_ms=(time_us + 1) / 1000,
                              event_groups_ms=[time_us / 1000] * 5,
                              wall_groups_ms=[(time_us + 1) / 1000] * 5,
                              warmup=10, repeats=50, groups=5)
                reference = {**timing, 'event_ms': 0.010, 'latency_ms': 0.011,
                             'event_groups_ms': [0.010] * 5, 'wall_groups_ms': [0.011] * 5}
                report = dict(status='ok', correct=True, candidate_timing=timing,
                              reference_timing=reference, source_sha256='source', evaluator_sha256='evaluator')
                (root / 'raw' / (stem + '.json')).write_text(json.dumps(report))
                row = dict(task='softmax', shape='[128, 1024]', variant=variant, block=256, tile=0,
                           round=index, status='ok', process_returncode=0,
                           event_us=time_us, wall_us=time_us + 1,
                           reference_event_us=10.0, reference_wall_us=11.0,
                           report='raw/' + stem + '.json')
                if failed_warp and variant == 'warp' and index == 3:
                    row.update(status='error', process_returncode=1)
                (root / 'raw' / (stem + '.run.json')).write_text(json.dumps(row))

    def test_ratio_uses_baseline_over_candidate_and_keeps_rounds(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.populate(root)
            summary, comparisons = aggregate(root)
            row = next(r for r in comparisons if r['task'] == 'softmax' and r['shape'] == '128x1024')
            self.assertAlmostEqual(row['baseline_over_optimized'], 1.2)
            self.assertAlmostEqual(row['pytorch_over_optimized'], 2.0)
            self.assertEqual([s['successful_rounds'] for s in summary], [3, 3])

    def test_failed_fast_candidate_is_not_selected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.populate(root, warp_time=0.001, failed_warp=True)
            _, comparisons = aggregate(root)
            row = next(r for r in comparisons if r['task'] == 'softmax' and r['shape'] == '128x1024')
            self.assertNotEqual(row['status'], 'ok')
            self.assertNotIn('optimized_event_us', row)

    def test_tiny_differences_are_not_called_confirmed_improvements(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.populate(root, warp_time=5.99)
            _, comparisons = aggregate(root)
            row = next(r for r in comparisons if r['task'] == 'softmax' and r['shape'] == '128x1024')
            self.assertIn('near-tie', row['observation'])

    def test_geometric_mean_and_interpolated_group_percentile(self):
        self.assertAlmostEqual(geometric([2.0, 0.5]), 1.0)
        self.assertAlmostEqual(percentile([1, 2, 3, 4, 5]), 4.6)


if __name__ == '__main__':
    unittest.main()
