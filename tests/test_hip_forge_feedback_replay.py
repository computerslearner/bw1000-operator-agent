"""Do not hallucinate hardware values, alter the menu, or confuse phrasing with decisions."""
from copy import deepcopy
import unittest

from analysis.hip_forge_feedback_replay import classify, hardware_signal, remove_observation


class PairedReplay(unittest.TestCase):
    def setUp(self):
        trial = {"round": 1, "parent_id": "parent", "mechanism": "catalog/example",
                 "promote": False, "statuses": {"A": "gain", "B": "loss"},
                 "timing": {"A": {"median": 3}}, "reasons": ["B:loss"], "graph_key": "old",
                 "isa_delta": {"A": 21}}
        group = {"details": [{"us": 100, "vs_torch": 0.5}, {"us": 80, "vs_torch": 1.5}],
                 "weakest": 0.5, "visits": 1, "mechanisms": ["catalog/example", "custom_hip_patch"],
                 "prior_attempts": [trial]}
        self.payload = {"round": 2, "portfolio": "parent", "groups": {"g": group},
                        "budget": {"requests": 2}, "attention": [{"group": "g", "attempts": 1,
                        "slow_shapes": 1, "excess_us": 50., "worst": 0.5, "split_evidence": False}]}

    def test_preserves_action_context_removes_measured_effects(self):
        self.payload.update(last_stall_reason={"g": "loss"}, tried_knobs_by_target={"g": [{"fingerprint": "a"}]})
        prior = deepcopy(self.payload)
        shadow = remove_observation(self.payload, "mixed", "g")
        self.assertEqual(prior, self.payload)
        self.assertEqual(shadow["groups"]["g"]["prior_attempts"], [
            {"round": 1, "mechanism": "catalog/example", "parent_id": "parent"}])
        self.assertEqual(shadow["budget"], prior["budget"])
        self.assertIsNone(shadow["last_stall_reason"]["g"])
        self.assertEqual(shadow["tried_knobs_by_target"], prior["tried_knobs_by_target"])
        self.payload["groups"]["g"]["split_options"] = {"branch": {"source": "old"}}
        with self.assertRaisesRegex(ValueError, "eligible"):
            remove_observation(self.payload, "mixed", "g")

    def test_unobserved_or_stale_hardware_is_not_masked(self):
        group = self.payload["groups"]["g"]
        self.assertFalse(hardware_signal(group))
        group["same_graph_initial_pmc"] = {"metrics": {"l2_read_amplification": None}}
        self.assertFalse(hardware_signal(group))
        group["same_graph_initial_pmc"]["metrics"]["l2_read_amplification"] = 1.35
        with self.assertRaises(ValueError):
            remove_observation(self.payload, "pmc", "g")
        self.payload["round"] = 1
        group["prior_attempts"] = []
        self.assertNotIn("same_graph_initial_pmc", remove_observation(self.payload, "pmc", "g")["groups"]["g"])
        self.payload["attention"][0]["worst"] = 0.6
        with self.assertRaisesRegex(ValueError, "leak"):
            remove_observation(self.payload, "pmc", "g")

    def test_identical_action_is_not_a_changed_decision(self):
        d = {"real_a": {"choice": "a", "evidence_used": "prior"}, "real_b": {"choice": "a"}}
        self.assertEqual(classify(d), "incomplete")
        d["masked"] = {"choice": "a", "evidence_used": "other text"}
        self.assertEqual(classify(d), "same_action")
        d["masked"]["choice"] = "b"
        self.assertEqual(classify(d), "changed_with_mask")
        d["real_b"]["choice"] = "c"
        self.assertEqual(classify(d), "repeat_varied")
