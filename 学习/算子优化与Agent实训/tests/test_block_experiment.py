"""第5课实验入口的保护测试；不需要GPU。"""
import copy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from exercises.block_experiment import prepare_output, run_command, validate_report


class BlockExperimentTests(unittest.TestCase):
    def setUp(self):
        timing = dict(event_ms=2.0, latency_ms=3.0,
                      event_groups_ms=[1., 2., 3., 2., 2.],
                      wall_groups_ms=[2., 3., 4., 3., 3.],
                      warmup=10, repeats=50, groups=5)
        self.report = dict(status='ok', correct=True, target='exercises', task='relu',
                           shape=[1024], block=64, source_sha256='source',
                           evaluator_sha256='evaluator', validation=dict(status='ok', cases=32),
                           candidate_timing=timing, reference_timing=copy.deepcopy(timing))

    def test_bad_reports_never_enter_summary(self):
        validate_report(self.report, 1024, 64, 'source', 'evaluator')
        for field, value in [('correct', False), ('shape', [1000]),
                             ('source_sha256', 'changed'), ('target', 'solutions')]:
            bad = copy.deepcopy(self.report); bad[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_report(bad, 1024, 64, 'source', 'evaluator')

    def test_invalid_timing_never_enters_summary(self):
        for value in [float('nan'), -1., 9.]:
            bad = copy.deepcopy(self.report)
            bad['candidate_timing']['event_groups_ms'][0] = value
            # 9 changes the median to 2 here; corrupt the reported median too.
            if value == 9.: bad['candidate_timing']['event_ms'] = 9.
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_report(bad, 1024, 64, 'source', 'evaluator')

    def test_existing_directory_and_contents_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'observation'
            prepare_output(folder)
            report = folder/'old.json'; report.write_text('keep')
            with self.assertRaises(FileExistsError): prepare_output(folder)
            self.assertEqual(report.read_text(), 'keep')

    def test_timeout_terminates_real_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(subprocess.TimeoutExpired):
                run_command([sys.executable, '-c', 'import time; time.sleep(30)'],
                            Path(tmp)/'timeout.log', 0.1)

    def test_failed_command_stops_and_keeps_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp)/'failure.log'
            with self.assertRaises(subprocess.CalledProcessError):
                run_command([sys.executable, '-c', 'print("bad answer"); raise SystemExit(2)'],
                            log, 10)
            self.assertIn('bad answer', log.read_text())


if __name__ == '__main__':
    unittest.main()
