import tempfile
import unittest
from pathlib import Path
import torch

from runner.compiler import load_candidate
from runner.correctness import run_cases


class CandidateTests(unittest.TestCase):
    def test_invalid_candidate_does_not_become_a_success(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "candidate.py"
            path.write_text("def build(:\n")
            with self.assertRaises(SyntaxError):
                load_candidate(path)
            path.write_text("answer = 42\n")
            with self.assertRaises(ValueError):
                load_candidate(path)

    def test_case_runner_uses_requested_shape_and_detects_unwritten_tail(self):
        rows = [{"N": 7, "seed": 0, "pattern": "tail_probe"}]
        policy = {"rtol": 1e-5, "atol": 1e-6}
        def good(a, b, y):
            y.copy_(torch.relu(a + b))
        def bad(a, b, y):
            y[:4].copy_(torch.relu(a[:4] + b[:4]))
        passed = run_cases({7: good}, rows, policy, device="cpu", synchronize=lambda: None)
        self.assertEqual(len(passed), 1)
        self.assertEqual(passed[0]["status"], "passed")
        failed = run_cases({7: bad}, rows, policy, device="cpu", synchronize=lambda: None)
        self.assertEqual(failed[0]["reason"], "nonfinite_output")
