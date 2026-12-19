import unittest

from optimization.continuous_inheritance import (
    VERSION,
    begin_round,
    current_parent,
    advance_stage,
    finish_round,
    handoff,
    initial_lineage,
    require_parent,
)

try:
    from agent.source_campaign import validate
except ModuleNotFoundError:
    # The Windows development shell does not carry the Linux/torch runtime.
    # The integration assertion runs in the BW1000 environment where the
    # campaign dependencies are installed.
    validate = None


class ContinuousInheritanceTests(unittest.TestCase):
    def state(self):
        state = {
            "spec": {"inheritance": initial_lineage("g0", "algorithm_structure")},
            "best": "g0",
        }
        state["lineage"] = state["spec"]["inheritance"]
        return state

    def test_current_parent_starts_at_g0_and_rejects_old_parent(self):
        state = self.state()
        self.assertEqual(current_parent(state), "g0")
        require_parent(state, "g0")
        with self.assertRaisesRegex(ValueError, "current incumbent"):
            require_parent(state, "old")

    def test_only_confirmed_candidate_is_promoted(self):
        state = self.state()
        begin_round(state, parent_id="g0", stage="algorithm_structure", action="patch")
        finish_round(state, parent_id="g0", child_id="c1", outcome="keep_baseline")
        self.assertEqual(current_parent(state), "g0")
        self.assertFalse(state["lineage"]["rounds"][-1]["promoted"])

        begin_round(state, parent_id="g0", stage="algorithm_structure", action="patch")
        finish_round(state, parent_id="g0", child_id="c2", outcome="confirmed", evidence="pair-2")
        self.assertEqual(current_parent(state), "c2")
        self.assertEqual(state["best"], "c2")
        self.assertTrue(state["lineage"]["rounds"][-1]["promoted"])

    def test_next_round_must_use_the_promoted_child(self):
        state = self.state()
        begin_round(state, parent_id="g0", stage="algorithm_structure", action="patch")
        finish_round(state, parent_id="g0", child_id="c1", outcome="confirmed")
        with self.assertRaisesRegex(ValueError, "current incumbent"):
            begin_round(state, parent_id="g0", stage="algorithm_structure", action="patch")
        begin_round(state, parent_id="c1", stage="algorithm_structure", action="patch")

    def test_handoff_requires_profile_refresh_and_preserves_root(self):
        state = self.state()
        begin_round(state, parent_id="g0", stage="algorithm_structure", action="patch")
        finish_round(state, parent_id="g0", child_id="c1", outcome="confirmed")
        result = handoff(state)
        self.assertEqual(result["version"], VERSION)
        self.assertEqual(result["root_g0_id"], "g0")
        self.assertEqual(result["current_incumbent_id"], "c1")
        self.assertEqual(result["next_stage"], "parallel_mapping")
        self.assertTrue(result["profile_refresh_required"])

    def test_advance_stage_resets_only_stage_budget(self):
        state = self.state()
        state.update(status="stopped", pending=None, used={"model": 2, "patch": 1, "profile": 1, "pair": 3})
        state["spec"]["active_stage"] = "algorithm_structure"
        self.assertEqual(advance_stage(state), "parallel_mapping")
        self.assertEqual(state["lineage"]["stage"], "parallel_mapping")
        self.assertEqual(state["spec"]["active_stage"], "parallel_mapping")
        self.assertEqual(state["used"], {"model": 0, "patch": 0, "profile": 0, "pair": 0})
        self.assertTrue(state["stage_history"][-1]["profile_refresh_required"])

    @unittest.skipUnless(validate is not None, "source campaign runtime dependencies are unavailable")
    def test_source_decision_cannot_patch_an_old_candidate(self):
        payload = {
            "allowed_actions": ["stop", "patch"],
            "incumbent_id": "c1",
            "inheritance": {"version": VERSION},
            "candidates": {
                "g0": {"valid": True, "allowed_actions": ["stop", "patch"]},
                "c1": {"valid": True, "allowed_actions": ["stop", "patch"]},
            },
            "evidence_ids": ["source:c1"],
            "evidence_owners": {"source:c1": ["c1"]},
        }
        decision = {
            "action": "patch", "parent_id": "g0", "reason": "old parent",
            "evidence_ids": ["source:c1"], "hypothesis": "h",
            "expected_observation": "o", "falsification": "f",
            "edits": [{"path": "kernel.py", "before": "x\n", "after": "y\n"}],
        }
        with self.assertRaisesRegex(ValueError, "current incumbent"):
            validate(decision, payload)


if __name__ == "__main__":
    unittest.main()

