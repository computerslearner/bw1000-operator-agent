"""A repeated mechanism is not necessarily a repeated implementation."""
import unittest

from analysis.hip_forge_repetition import proposal_key, summarize


class RepetitionTest(unittest.TestCase):
    def test_signature_holds_lineage_and_exact_response(self):
        lock = dict(parent_bundle="p", regime="group", source="view", regime_version="geometry", mechanism="mode")
        reply = dict(ticket="a", action="custom_hip_patch", kernel_body="f();", block_x=64, risk="", steps="")
        key = proposal_key(lock, reply)
        self.assertEqual(key, proposal_key(dict(lock, round=2), dict(reply, risk="new", steps="other", ticket="b")))
        for field in lock:
            self.assertNotEqual(key, proposal_key({**lock, field: "new"}, reply))
        for field in ("action", "kernel_body", "block_x"):
            self.assertNotEqual(key, proposal_key(lock, {**reply, field: "new"}))

    def test_repeat_counts_are_disjoint_and_cost_uses_only_resubmissions(self):
        case = dict(stage="gate2_published", status="numeric_fail", builds=10, round=1, action="instantiate_skeleton",
                    key="a", tokens=35, group="wide", attempt=0, mechanism="catalog/accum_mode=fp32")
        r = summarize([case, dict(case, attempt=1), dict(case, round=2, key="b"),
                       dict(case, round=3), dict(case, round=3, attempt=1, stage="gate0_preflight",
                                                 status=None, builds=0, tokens=12)])
        self.assertEqual(r["counts"], {"decoded": 5, "repairs": 2, "same_turn": 2, "other_turn": 1,
                                      "after_failure": 3, "after_numeric": 3, "duplicate_evaluations": 2,
                                      "duplicate_tokens": 82, "duplicate_builds": 20})
        self.assertEqual(r["actions"], {"instantiate_skeleton": 3})
        self.assertEqual([x["previous"] for x in r["repeats"]], [1, 1, 3])
        self.assertEqual(summarize([case])["repeats"], [])
