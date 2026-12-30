"""Unit tests for P4 fair single-agent self-repair, budget caps, and real stagnation triggers."""
import json
import tempfile
import unittest
from pathlib import Path

from agent.hip_skeleton_agent import (
    LLMCallResult,
    check_external_budget,
    evaluate_stagnation_triggers,
    run_skeleton_campaign,
)
from tests.test_hip_skeleton_agent import _FakeEngine, _FakeTransport


class _SingleRepairTransport(_FakeTransport):
    """Fake transport that fails once on materialize then succeeds on self-repair."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def invoke(self, *, role, system_prompt, user_payload, schema, receipt_dir, max_tokens=4096):
        self.calls.append((role, dict(user_payload)))
        receipt_dir.mkdir(parents=True, exist_ok=True)
        if len(self.calls) == 1:
            parsed = {
                "target_regime_id": "decode_short",
                "hypothesis": "test fair single repair",
                "action": "instantiate_skeleton",
                "knobs_json": json.dumps({"threads_per_row": 256, "rows_per_block": 4}),
                "hip_source": "",
                "grid_x": "",
                "grid_y": "",
                "grid_z": "",
                "block_x": "",
                "block_y": "",
                "block_z": "",
                "stop_early": False,
            }
        else:
            parsed = {
                "diagnosis": "fix illegal rpb>1 with tpr!=64",
                "action": "instantiate_skeleton",
                "knobs_json": json.dumps({"threads_per_row": 64, "rows_per_block": 4, "vec_width": 8, "accum_mode": "kahan_f32"}),
                "hip_source": "",
                "grid_x": "",
                "grid_y": "",
                "grid_z": "",
                "block_x": "",
                "block_y": "",
                "block_z": "",
            }
        (receipt_dir / "response.json").write_text(json.dumps(parsed), encoding="utf-8")
        return LLMCallResult(parsed=parsed, prompt_tokens=10, completion_tokens=5, elapsed_s=0.1, raw_text=json.dumps(parsed))


class FairCollaborationTests(unittest.TestCase):
    def test_stagnation_ignores_low_roofline_and_triggers_on_real_signals(self):
        grouped = {"wide_aligned": [{"shape_id": "S", "values": [512, 4096]}]}
        state = {"wide_aligned": {"promoted_count": 0, "consecutive_failures": 1, "consecutive_all_flat": 1, "error_signatures": []}}
        self.assertEqual(evaluate_stagnation_triggers(state, grouped), {})
        state["wide_aligned"]["consecutive_failures"] = 2
        self.assertEqual(evaluate_stagnation_triggers(state, grouped), {"wide_aligned": ["consecutive_failures>=2"]})
        state["wide_aligned"]["consecutive_failures"] = 0
        state["wide_aligned"]["consecutive_all_flat"] = 2
        self.assertEqual(evaluate_stagnation_triggers(state, grouped), {"wide_aligned": ["consecutive_all_flat>=2"]})
        state["wide_aligned"]["consecutive_all_flat"] = 0
        state["wide_aligned"]["error_signatures"] = [
            {"stage": "gate2_correctness", "kind": "tol_exceeded:bad=1:mag=1e-5"},
            {"stage": "gate2_correctness", "kind": "tol_exceeded:bad=1:mag=1e-5"},
        ]
        self.assertEqual(evaluate_stagnation_triggers(state, grouped), {"wide_aligned": ["repeated_error_signature>=2"]})

    def test_external_budget_caps_stop_cleanly(self):
        self.assertIsNone(check_external_budget({"total_requests": 2, "prompt_tokens": 100, "completion_tokens": 50}, elapsed_s=5.0, max_llm_calls=4, max_total_tokens=200, max_wall_s=10.0))
        self.assertIn("max_llm_calls", check_external_budget({"total_requests": 4, "prompt_tokens": 0, "completion_tokens": 0}, elapsed_s=1.0, max_llm_calls=4))
        self.assertIn("max_total_tokens", check_external_budget({"total_requests": 1, "prompt_tokens": 120, "completion_tokens": 90}, elapsed_s=1.0, max_total_tokens=200))
        self.assertIn("max_wall_s", check_external_budget({"total_requests": 1, "prompt_tokens": 0, "completion_tokens": 0}, elapsed_s=11.0, max_wall_s=10.0))

    def test_fair_single_agent_gets_self_repair_charged_to_single_agent(self):
        with tempfile.TemporaryDirectory() as td:
            tr = _SingleRepairTransport()
            eng = _FakeEngine()
            traj = run_skeleton_campaign(
                task_key="reduce_sum_v1",
                arm="single_agent",
                rounds=1,
                max_repairs=1,
                out_dir=Path(td),
                transport=tr,
                engine=eng,
                fair_single_agent=True,
            )
            self.assertEqual(traj["cost_ledger"]["single_agent_requests"], 2)
            self.assertEqual(traj["cost_ledger"]["debugger_requests"], 0)
            self.assertTrue(traj["plan"]["fair_single_agent"])
            self.assertEqual(len(traj["rounds"][0]["attempts"]), 2)
            self.assertFalse(traj["rounds"][0]["attempts"][0]["passed"])
            self.assertTrue(traj["rounds"][0]["attempts"][1]["passed"])

    def test_budget_cap_stops_campaign_before_round_two(self):
        with tempfile.TemporaryDirectory() as td:
            tr = _SingleRepairTransport()
            eng = _FakeEngine()
            traj = run_skeleton_campaign(
                task_key="reduce_sum_v1",
                arm="single_agent",
                rounds=3,
                max_repairs=1,
                out_dir=Path(td),
                transport=tr,
                engine=eng,
                fair_single_agent=True,
                max_llm_calls=2,
            )
            self.assertEqual(len(traj["rounds"]), 1)
            self.assertEqual(traj["cost_ledger"]["total_requests"], 2)


if __name__ == "__main__":
    unittest.main()
