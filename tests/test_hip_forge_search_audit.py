"""Q07 postflight: reject incorrect charges, replayed windows and plan substitution."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent.hip_forge_generation import digest, save
from analysis.hip_forge_search_audit import charge_step, verify_schedule


class SearchReplay(unittest.TestCase):
    def test_failed_build_and_each_side_of_each_window_are_charged(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            save(root / "judge-0/request-state.json", dict(prompt_tokens=25, completion_tokens=8))
            save(root / "code-0/request-state.json", dict(prompt_tokens=32, completion_tokens=16))
            save(root / "code-0/challenge/trial/eval_receipt.json", {"status": "numeric_fail"})
            save(root / "code-1/challenge/trial/eval_receipt.json", {"status": "provisional_pass"})
            pair = root / "code-1/challenge/vs-parent"
            save(pair / "pair.json", {"ids": ["A", "B"]})
            for term in ("control-1", "control-2", "screen", "confirm-1", "confirm-2"):
                save(pair / (term + ".json"), {})
            counts = dict(requests=2, tokens=81, builds=40, shape_windows=10)
            empty = dict.fromkeys(counts, 0)
            self.assertEqual(charge_step(root, counts, counts, empty), counts)
            for metric in counts:
                with self.subTest(field=metric), self.assertRaisesRegex(ValueError, metric):
                    charge_step(root, {**counts, metric: counts[metric]-1}, counts, empty)
            self.assertEqual(sum(empty.values()), 0)

    def test_reject_rewritten_fixed_plan_even_if_choices_are_legal(self):
        with TemporaryDirectory() as d:
            out = Path(d)
            run = {"context": {"arm": "F"}, "limits": {"rounds": 1}}
            step = dict(choice="X::other", hypothesis="one",
                        falsifier="No reproducible full-call gain with preserved correctness and protected shapes.")
            save(out / "fixed-plan.json", dict(anchor="a", context=run["context"], input=digest({}), steps=[step]))
            raw = {"step_01": "X::first", "hypothesis_01": "one"}
            offer = {"groups": {"X": {"details": [], "mechanisms": ["first", "other"]}}}
            with patch("analysis.hip_forge_search_audit.model_request", return_value=(raw, {}, {})):
                with self.assertRaisesRegex(ValueError, "substituted"):
                    verify_schedule(out, run, {"candidate_id": "a"}, offer, {}, [])
