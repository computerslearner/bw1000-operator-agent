"""Mechanism labels and isolated reversion must be earned from evidence."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from analysis.hip_forge_mechanism import claim_allowed, classify
from agent.hip_skeleton_agent import GateOutcome
from optimization.hip_geometry_routing import variant_for
from optimization.hip_gfx936_library import apply_slot_patch, extract_slots
from optimization.hip_safe_baseline import build_safe_portfolio
from scripts.hip_forge import check_reversal


class MeasuredChange(unittest.TestCase):
    def test_execution_labels(self):
        def label(action, code=False, launch=True, **kw):
            return classify(action=action, same_code=code, same_launch=launch, **kw)
        self.assertEqual(label("custom_hip_patch", True), "equivalent_execution")
        self.assertEqual(label("custom_hip_patch", True, False), "launch_only")
        self.assertEqual(label("custom_hip_patch"), "source_pending_review")
        self.assertEqual(label("slot_patch", slot="REDUCE_MAIN_LOOP"), "isolated_slot_pending_review")
        self.assertEqual(label("custom_hip_patch", False, False), "mixed_source_launch")
        self.assertEqual(label("split"), "geometry_route")
        for new, expected in (({"bm": 64}, "parameter_change"), ({"pipeline": "sync"}, "catalog_selection")):
            self.assertEqual(label("instantiate_skeleton", before={"bm": 32}, after=new), expected)

    def test_independent_claim_needs_all_fields(self):
        data = dict(parent="A", child="B", source_diff="d", independent_gain=True, eligible_for_review=True,
                    retained=True, executed_shapes=["S01"], controlled=False)
        review = dict(parent="A", child="B", reviewer="independent reader", reviewed_diff="d",
                      before_steps=["sum"], after_steps=["compensated sum"], catalog_excluded=True,
                      isolated_reversal_verified=True, type="algorithm_steps")
        self.assertEqual(claim_allowed(data, review), "algorithm_steps")
        self.assertEqual(claim_allowed({**data, "controlled": True}, review), "none")
        for field in review:
            self.assertEqual(claim_allowed(data, {k: v for k, v in review.items() if k != field}), "pending")
        self.assertEqual(claim_allowed({**data, "retained": False}, review), "none")

    def test_controlled_slot_patches_only_its_body(self):
        key = "add_relu_fp16_v1"
        p = build_safe_portfolio(key)
        engine = Mock(task_key=key)
        initial = {"candidate_id": "initial", "report": "original"}
        left = {"candidate_id": "left", "report": "measured"}
        def retain(parent, *args, **kwargs):
            self.parent = parent
        with (
            TemporaryDirectory() as tmp,
            patch("agent.hip_forge_runtime.shared_start", return_value=(p, initial)),
            patch("agent.hip_forge_search.evaluate", return_value=(left, GateOutcome(True))),
            patch("agent.hip_forge_search.snapshot", side_effect=retain),
            patch("agent.hip_forge_search.restore", side_effect=lambda *a, **kw: (self.parent, left)),
            patch("agent.hip_forge_search.verify_routes"),
            patch("agent.hip_forge_search.read"),
            patch("scripts.hip_forge.read"),
            patch("scripts.hip_forge.evaluate", return_value=({"candidate_id": "right"}, GateOutcome(True))),
            patch("analysis.hip_forge_mechanism.difference", return_value=({"executed_shapes": []}, "diff")),
            patch("analysis.hip_forge_mechanism.reversal") as reverse,
        ):
            check_reversal(engine, Path(tmp), {"start": "start"}, {})
            _, parent, trial, _, _, rid, _ = reverse.call_args.args
            a, b = variant_for(parent, rid), variant_for(trial, rid)
            slot = reverse.call_args.kwargs["slot"]
            self.assertEqual(a.launch_spec, b.launch_spec)
            self.assertNotEqual(a.hip_source, b.hip_source)
            self.assertEqual(apply_slot_patch(b.hip_source, slot, extract_slots(a.hip_source)[slot]["body"]),
                             a.hip_source)
