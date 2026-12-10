"""第7课学生闭环的逻辑测试；真实GPU由单独命令验证。"""
import json
import math
from pathlib import Path
import tempfile
import unittest

from exercises.agent import decide
from exercises.feedback_loop import run_loop
from exercises.search import best_report, search


class Lesson7StudentTests(unittest.TestCase):
    def test_best_report_filters_wrong_and_nonfinite_results(self):
        reports = [
            {"status": "ok", "correct": False, "latency_ms": 0.1},
            {"status": "ok", "correct": True, "latency_ms": math.nan},
            {"status": "ok", "correct": True, "latency_ms": 3.0, "candidate": 64},
            {"status": "ok", "correct": True, "latency_ms": 4.0, "candidate": 128},
        ]
        self.assertEqual(best_report(reports)["candidate"], 64)

    def test_search_counts_exceptions_against_budget(self):
        def evaluate(candidate):
            if candidate == 64:
                raise RuntimeError("compile failed")
            return {"status": "ok", "correct": True, "latency_ms": float(candidate)}

        reports = search([64, 128, 256], evaluate, budget=2)
        self.assertEqual(len(reports), 2)
        self.assertEqual(reports[0]["status"], "error")
        self.assertEqual(reports[1]["candidate"], 128)

    def test_decide_selects_untried_allowed_blocks(self):
        history = [{"candidate": 64}, {"block": 128, "status": "error"}]
        self.assertEqual(decide(history, 2)["block"], 256)
        self.assertIsNone(decide([{"candidate": b} for b in (64, 128, 256, 512)], 1))

    def test_feedback_loop_saves_failures_and_best(self):
        def fake_evaluate(block, **kwargs):
            if block == 128:
                raise RuntimeError("timeout")
            return {"status": "ok", "correct": True, "latency_ms": 10.0 - block / 100.0}

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "trajectory.json"
            result = run_loop(
                evaluate=fake_evaluate,
                budget=3,
                output=output,
                candidates=[64, 128, 256],
            )
            self.assertEqual(len(result["reports"]), 3)
            self.assertEqual(result["reports"][1]["status"], "error")
            self.assertEqual(result["best"]["candidate"], 256)
            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(saved["attempts"], 3)


if __name__ == "__main__":
    unittest.main()
