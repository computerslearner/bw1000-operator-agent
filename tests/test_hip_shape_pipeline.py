import tempfile
import unittest
from pathlib import Path

from agent.hip_shape_pipeline import ShapeCandidatePipeline
from optimization.hip_campaign import FeedbackAttempt, TimingGate


def attempt(candidate_id="c" * 64):
    return FeedbackAttempt("p" * 64, {"action": "patch"}, None, candidate_id, None)


class Backend:
    def __init__(self, compile_status="passed", correctness_status="passed", timing_passed=True):
        self.compile_status = compile_status
        self.correctness_status = correctness_status
        self.timing_passed = timing_passed
        self.timed = False

    def compile_candidate(self, candidate_id, work_dir):
        return {"status": self.compile_status, "structural_changed": True, "candidate_id": candidate_id}

    def check_correctness(self, candidate_id, work_dir):
        return {"status": self.correctness_status, "candidate_id": candidate_id}

    def compare_same_card(self, parent_id, candidate_id, shape_id, work_dir):
        self.timed = True
        return TimingGate(self.timing_passed, 100.0, 95.0 if self.timing_passed else 100.0,
                          0.0526 if self.timing_passed else 0.0, 0.0, 0.01, 0.03, {})


class ShapePipelineTests(unittest.TestCase):
    def test_compile_failure_stops_before_correctness_and_timing(self):
        backend = Backend(compile_status="failed")
        with tempfile.TemporaryDirectory() as tmp:
            result = ShapeCandidatePipeline(backend, Path(tmp)).run(attempt=attempt(), shape_id="A")
        self.assertEqual(result["status"], "compile_failed")
        self.assertFalse(backend.timed)

    def test_correctness_failure_stops_before_timing(self):
        backend = Backend(correctness_status="failed")
        with tempfile.TemporaryDirectory() as tmp:
            result = ShapeCandidatePipeline(backend, Path(tmp)).run(attempt=attempt(), shape_id="A")
        self.assertEqual(result["status"], "correctness_failed")
        self.assertFalse(backend.timed)

    def test_success_promotes_and_records_three_stages(self):
        backend = Backend()
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = ShapeCandidatePipeline(backend, Path(tmp))
            result = pipeline.run(attempt=attempt(), shape_id="A")
        self.assertEqual(result["decision"], "promote")
        self.assertEqual([row["stage"] for row in pipeline.receipts], ["compile", "correctness", "timing"])

    def test_timing_rejection_keeps_g0(self):
        backend = Backend(timing_passed=False)
        with tempfile.TemporaryDirectory() as tmp:
            result = ShapeCandidatePipeline(backend, Path(tmp)).run(attempt=attempt(), shape_id="A")
        self.assertEqual(result["decision"], "retain_g0")
        self.assertEqual(result["status"], "timing_rejected")

    def test_no_candidate_is_not_sent_to_backend(self):
        backend = Backend()
        failed = FeedbackAttempt("p" * 64, {"action": "stop"}, None, None, None)
        with tempfile.TemporaryDirectory() as tmp:
            result = ShapeCandidatePipeline(backend, Path(tmp)).run(attempt=failed, shape_id="A")
        self.assertEqual(result["status"], "no_candidate")
        self.assertFalse(backend.timed)


if __name__ == "__main__":
    unittest.main()
