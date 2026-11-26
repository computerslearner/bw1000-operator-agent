import copy
import json
import tempfile
import unittest
from pathlib import Path

from agent.run import load_config, run, validate_config
from runner.contract import ROOT
from runner.evaluate import validate_candidate


def report(status="passed", latency=10.0, *, check_only=False):
    return {"status": status, "compile": {"status": "passed"},
            "correctness": {"status": "passed"},
            "task_hash": "same-task", "environment_id": "same-env",
            "timing": ({"status": "skipped"} if check_only else {
                "status": "passed", "shapes": [
                    {"N": 1003, "stable": True,
                     "candidate": {"median_us": latency}},
                    {"N": 1024, "stable": True,
                     "candidate": {"median_us": latency * 2}}]})}


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT / "configs/agent_add_relu.json")

    def execute(self, reports, **kwargs):
        calls = []
        def evaluate(source, **plan):
            calls.append((source, plan))
            return reports[len(calls) - 1], Path("reports/example/report.json")
        with tempfile.TemporaryDirectory() as tmp:
            result, path = run(self.config, output_root=Path(tmp),
                               evaluator=evaluate, **kwargs)
            self.assertEqual(json.loads(path.read_text()), result)
        return result, calls

    def test_legacy_path_snapshots_the_canonical_backend_source(self):
        old = validate_candidate("kernels/add_relu_fp32.py")
        new = validate_candidate("kernels/hcu/add_relu_fp32.py")
        self.assertEqual(old, new)
        self.assertIn("tilelang.compile", old.read_text())

    def test_config_rejects_wrong_backend_task_duplicate_and_outside_source(self):
        for key, value in (("backend", "cuda"), ("task_id", "softmax_v1")):
            bad = copy.deepcopy(self.config)
            bad[key] = value
            with self.assertRaises(ValueError):
                validate_config(bad)
        bad = copy.deepcopy(self.config)
        bad["candidates"].append(copy.deepcopy(bad["candidates"][0]))
        with self.assertRaises(ValueError):
            validate_config(bad)
        for source in ("tasks/add_relu_fp32_v1/reference.py", "../other.py"):
            bad = copy.deepcopy(self.config)
            bad["candidates"][0]["source"] = source
            with self.assertRaises(ValueError):
                validate_config(bad)

    def test_config_rejects_invalid_plan_and_duplicate_evaluation(self):
        for value in (True, 0, -1, 1.5, 65537):
            bad = copy.deepcopy(self.config)
            bad["candidates"][0]["plan"]["block"] = value
            with self.assertRaises(ValueError):
                validate_config(bad)
        bad = copy.deepcopy(self.config)
        bad["candidates"][1]["plan"] = bad["candidates"][0]["plan"].copy()
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_budget_includes_baseline_and_failure_keeps_baseline(self):
        result, calls = self.execute([report(), report("correctness_failed")],
                                     max_attempts=2)
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["cost"]["evaluation_attempts"], 2)
        self.assertEqual(result["best_candidate_id"], "baseline")
        self.assertIsNone(result["evaluations"][1]["score"])
        self.assertEqual(result["cost"]["model_calls"], 0)
        self.assertFalse(result["formal_performance_eligible"])

    def test_stable_faster_candidate_is_selected_without_changing_source(self):
        result, calls = self.execute([report(), report(latency=5)], max_attempts=2)
        self.assertEqual(result["best_candidate_id"], "block512")
        self.assertAlmostEqual(result["evaluations"][1]["score"], 2.0)
        self.assertTrue(all(not c[1]["check_only"] for c in calls))

    def test_unstable_or_changed_environment_cannot_win(self):
        unstable = report(latency=1)
        unstable["timing"]["shapes"][0]["stable"] = False
        changed = report(latency=1)
        changed["environment_id"] = "different-env"
        for candidate in (unstable, changed):
            result, _ = self.execute([report(), candidate], max_attempts=2)
            self.assertEqual(result["best_candidate_id"], "baseline")
            self.assertIsNone(result["evaluations"][1]["score"])

    def test_check_only_does_not_produce_a_performance_winner(self):
        result, calls = self.execute([report(check_only=True)], check_only=True)
        self.assertIsNone(result["best_candidate_id"])
        self.assertEqual(result["evaluations"][0]["correctness_status"], "passed")
        self.assertTrue(calls[0][1]["check_only"])

    def test_failed_baseline_stops_before_candidate(self):
        result, calls = self.execute([report("compile_failed")], max_attempts=2)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["status"], "baseline_failed")

    def test_live_receives_real_feedback_and_cannot_choose_unregistered_id(self):
        seen = []
        def choose(candidates, history):
            seen.append((candidates, history))
            return "not-registered", {"total_tokens": 12}
        result, calls = self.execute([report()], policy="live", max_attempts=2,
                                     choose=choose)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["status"], "decision_failed")
        self.assertEqual(result["cost"]["model_calls"], 1)
        self.assertEqual(result["cost"]["model_tokens"], 12)
        self.assertEqual(seen[0][1][0]["candidate_id"], "baseline")
        self.assertEqual(seen[0][1][0]["score"], 1.0)

    def test_live_valid_choice_executes_once_and_records_cost(self):
        def choose(candidates, history):
            return candidates[0]["id"], {"total_tokens": 9}
        result, calls = self.execute([report(), report(latency=20)], policy="live",
                                     max_attempts=8, choose=choose)
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["stop_reason"], "candidate_space_exhausted")
        self.assertEqual(result["cost"]["model_calls"], 1)
        self.assertEqual(result["cost"]["model_tokens"], 9)
        self.assertEqual(result["best_candidate_id"], "baseline")

    def test_failed_model_request_is_counted_and_keeps_the_baseline(self):
        def choose(candidates, history):
            raise TimeoutError("model unavailable")
        result, calls = self.execute([report()], policy="live", max_attempts=2,
                                     choose=choose)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["status"], "decision_failed")
        self.assertEqual(result["cost"]["model_calls"], 1)
        self.assertEqual(result["cost"]["model_usage_unknown_calls"], 1)
        self.assertEqual(result["best_candidate_id"], "baseline")

    def test_changed_shape_set_cannot_win(self):
        candidate = report(latency=1)
        candidate["timing"]["shapes"] = candidate["timing"]["shapes"][:1]
        result, _ = self.execute([report(), candidate], max_attempts=2)
        self.assertEqual(result["best_candidate_id"], "baseline")
        self.assertIsNone(result["evaluations"][1]["score"])


if __name__ == "__main__":
    unittest.main()
