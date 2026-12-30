"""End-to-end deterministic tests for multi-shape HIP campaigns, isolated Debugger, splits, and audit."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent.hip_campaign import SimulatedEvaluatorBackend, run_hip_multishape_campaign
from agent.hip_roles import ScriptedModelDispatcher
from analysis.hip_multishape_audit import audit_hip_campaign
from optimization.hip_compiler import MockHipccBackend
from optimization.hip_multishape import classify_operator_shape

VALID_MBS_TALL_HIP = """#include "hip_shape_abi.h"
extern "C" __global__ void mbs_tall_opt(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    const __half* __restrict__ bias,
    __half* __restrict__ output) {
    int row = blockIdx.y * 128 + threadIdx.x;
    int col = blockIdx.x * 64;
    if (row < HIP_DIM_M && col < HIP_DIM_N && 0 < HIP_DIM_K) {
        float acc = hlk_f16_to_f32(a[row * HIP_DIM_K]) * hlk_f16_to_f32(b[col]);
        __half c = hlk_f32_to_f16_rn(acc);
        __half d = hlk_f32_to_f16_rn(hlk_f16_to_f32(c) + hlk_f16_to_f32(bias[col]));
        float v = hlk_f16_to_f32(d);
        output[row * HIP_DIM_N + col] = hlk_f32_to_f16_rn(v / (1.0f + expf(-v)));
    }
}
"""

BROKEN_WAVE32_RED_HIP = """#include "hip_shape_abi.h"
extern "C" __global__ void red_wide_opt(
    const __half* __restrict__ x,
    float* __restrict__ output) {
    float v = hlk_f16_to_f32(x[blockIdx.x * HIP_DIM_N + threadIdx.x]);
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset);
    }
    if (threadIdx.x == 0 && blockIdx.x < HIP_DIM_M) output[blockIdx.x] = v;
}
"""

FIXED_WAVE64_RED_HIP = """#include "hip_shape_abi.h"
extern "C" __global__ void red_wide_opt(
    const __half* __restrict__ x,
    float* __restrict__ output) {
    float v = hlk_f16_to_f32(x[blockIdx.x * HIP_DIM_N + threadIdx.x]);
    v = hlk_wave64_sum_f32(v);
    if (threadIdx.x == 0 && blockIdx.x < HIP_DIM_M) output[blockIdx.x] = v;
}
"""


class TestHipCampaignAndAudit(unittest.TestCase):
    def test_e2e_multishape_promotion_and_unseen_holdout_generalization(self):
        dispatcher = ScriptedModelDispatcher({
            "judge": [{
                "action": "optimize",
                "target_regime_id": "tall_long_k",
                "bottleneck_class": "mmac_precision_throughput",
                "primitive_id": "mmac_f16_in_f32_acc_dual_round_epilogue",
                "launch_plan": {
                    "symbol": "mbs_tall_opt",
                    "block": [256, 1, 1],
                    "grid_expr": ["ceildiv(N, 64)", "ceildiv(M, 128)", 1],
                    "shared_bytes_expr": 16384,
                },
                "split_rule": None,
                "hypothesis": "Switch fused tall_long_k to FP16-input MMAC with dual FP16 epilogue rounding.",
                "falsification": "Reject if VGPR > 128 or L04/M02 regresses.",
            }],
            "coder": [{
                "symbol": "mbs_tall_opt",
                "hip_source": VALID_MBS_TALL_HIP,
                "launch_spec": {
                    "symbol": "mbs_tall_opt",
                    "block": [256, 1, 1],
                    "grid_expr": ["ceildiv(N, 64)", "ceildiv(M, 128)", 1],
                    "shared_bytes_expr": 16384,
                },
                "change_summary": "Macro-parametric tall_long_k fused kernel.",
            }],
        })
        evaluator = SimulatedEvaluatorBackend(speedups_by_call=[{"M02": 1.12, "L04": 1.38}])

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_mbs"
            traj = run_hip_multishape_campaign(
                task_key="matmul_bias_silu_v1",
                out_dir=run_dir,
                dispatcher=dispatcher,
                evaluator=evaluator,
                compiler=MockHipccBackend(),
                arm="full_isa_pmc",
                max_rounds=1,
            )
            self.assertEqual(traj["history"][0]["gate_outcome"], "promote_regime")
            self.assertEqual(traj["cost_ledger"]["debugger_requests"], 0)
            self.assertIn("tall_long_k", traj["portfolio"]["variants"])

            audit = audit_hip_campaign(run_dir)
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["promoted_regimes"], ["tall_long_k"])
            self.assertEqual(audit["verified_receipts"], 2)

    def test_on_demand_debugger_repairs_in_isolated_context(self):
        dispatcher = ScriptedModelDispatcher({
            "judge": [
                {
                    "action": "optimize",
                    "target_regime_id": "wide_aligned",
                    "bottleneck_class": "wave_reduction_sync",
                    "primitive_id": "wave64_shfl_xor_tree_reduce",
                    "launch_plan": {"symbol": "red_wide_opt", "block": [256, 1, 1], "grid_expr": ["M", 1, 1], "shared_bytes_expr": 0},
                    "split_rule": None,
                    "hypothesis": "Use Wave64 shuffle reduction across wide rows.",
                    "falsification": "Reject if L04 regresses.",
                },
                {
                    "action": "stop",
                    "target_regime_id": "wide_aligned",
                    "bottleneck_class": "none",
                    "primitive_id": "none",
                    "hypothesis": "Converged.",
                    "falsification": "N/A",
                },
            ],
            "coder": [{
                "symbol": "red_wide_opt",
                "hip_source": BROKEN_WAVE32_RED_HIP,
                "launch_spec": {"symbol": "red_wide_opt", "block": [256, 1, 1], "grid_expr": ["M", 1, 1], "shared_bytes_expr": 0},
                "change_summary": "Initial draft with Wave32 bug.",
            }],
            "debugger": [{
                "symbol": "red_wide_opt",
                "hip_source": FIXED_WAVE64_RED_HIP,
                "launch_spec": {"symbol": "red_wide_opt", "block": [256, 1, 1], "grid_expr": ["M", 1, 1], "shared_bytes_expr": 0},
                "root_cause": "Replaced 16-lane shuffle loop with full Wave64 hlk_wave64_sum_f32.",
            }],
        })
        evaluator = SimulatedEvaluatorBackend(speedups_by_call=[{"M02": 1.08, "L01": 1.11, "L02": 1.15, "L04": 1.24}])

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_red"
            traj = run_hip_multishape_campaign(
                task_key="reduce_sum_v1",
                out_dir=run_dir,
                dispatcher=dispatcher,
                evaluator=evaluator,
                compiler=MockHipccBackend(),
                arm="full_isa_pmc",
                max_rounds=2,
            )
            self.assertEqual(traj["cost_ledger"]["debugger_requests"], 1)
            self.assertEqual(traj["history"][0]["repairs_used"], 1)
            self.assertEqual(traj["history"][0]["gate_outcome"], "promote_regime")

            # Audit guarantees round-2 Judge prompt has zero Debugger traceback leakage
            audit = audit_hip_campaign(run_dir)
            self.assertTrue(audit["passed"])
            # Holdout check for reduce_sum_v1 (paired_agent_holdout_v1.json includes reduce_sum_v1!)
            self.assertGreaterEqual(len(audit["holdout_generalization_checks"]), 1)

    def test_intra_regime_conflict_triggers_monotonic_split_candidate(self):
        dispatcher = ScriptedModelDispatcher({
            "judge": [{
                "action": "optimize",
                "target_regime_id": "tall_long_k",
                "bottleneck_class": "l2_tile_locality",
                "primitive_id": "l2_tile_swizzle_group",
                "launch_plan": {"symbol": "mbs_tall_opt", "block": [256, 1, 1], "grid_expr": ["ceildiv(N, 64)", "ceildiv(M, 128)", 1], "shared_bytes_expr": 16384},
                "split_rule": None,
                "hypothesis": "Large tile helps L04 but may regress M02.",
                "falsification": "Split if M02 regresses.",
            }],
            "coder": [{
                "symbol": "mbs_tall_opt",
                "hip_source": VALID_MBS_TALL_HIP,
                "launch_spec": {"symbol": "mbs_tall_opt", "block": [256, 1, 1], "grid_expr": ["ceildiv(N, 64)", "ceildiv(M, 128)", 1], "shared_bytes_expr": 16384},
                "change_summary": "Large tile candidate.",
            }],
        })
        # L04 (4096x512x4096) gains 1.35x, M02 (2048x128x512) regresses 0.85x
        evaluator = SimulatedEvaluatorBackend(speedups_by_call=[{"M02": 0.85, "L04": 1.35}])

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_split"
            traj = run_hip_multishape_campaign(
                task_key="matmul_bias_silu_v1",
                out_dir=run_dir,
                dispatcher=dispatcher,
                evaluator=evaluator,
                compiler=MockHipccBackend(),
                arm="full_isa_pmc",
                max_rounds=1,
            )
            turn = traj["history"][0]
            self.assertEqual(turn["gate_outcome"], "split_candidate")
            self.assertIsNotNone(turn["suggested_split"])
            self.assertIn(turn["suggested_split"]["op"], (">=", "<="))
            # A monotonic child may retain gains, but no regressing shape may
            # route to it. Check the persisted dispatch rather than just the proposal.
            applied = turn["split_applied"]
            self.assertEqual(applied["gain_shapes"], ["L04"])
            self.assertEqual(applied["loss_shapes"], ["M02"])
            self.assertEqual(applied["bundle_id"], traj["final_candidate_id"])
            self.assertNotEqual(applied["bundle_id"], applied["inherited_gate2_candidate_id"])
            child = applied["child_regime"]
            self.assertEqual(set(traj["portfolio"]["variants"]), {child})
            splits = traj["portfolio"]["custom_splits"]
            self.assertEqual(len(splits), 1)
            for dims, expected in [([2048, 128, 512], "tall_long_k"), ([4096, 512, 4096], child)]:
                route = classify_operator_shape("matmul_bias_silu_v1", dims, custom_splits=splits)
                self.assertEqual(route["regime_id"], expected)

    def test_blind_and_wall_only_ablation_anti_leakage_audit(self):
        for arm in ("blind_hip", "wall_only"):
            dispatcher = ScriptedModelDispatcher({
                "judge": [{
                    "action": "optimize",
                    "target_regime_id": "tall_long_k",
                    "bottleneck_class": "mmac_precision_throughput",
                    "primitive_id": "mmac_f16_in_f32_acc_dual_round_epilogue",
                    "launch_plan": {"symbol": "mbs_tall_opt", "block": [256, 1, 1], "grid_expr": ["ceildiv(N, 64)", "ceildiv(M, 128)", 1], "shared_bytes_expr": 16384},
                    "split_rule": None,
                    "hypothesis": "Ablation test.",
                    "falsification": "N/A",
                }],
                "coder": [{
                    "symbol": "mbs_tall_opt",
                    "hip_source": VALID_MBS_TALL_HIP,
                    "launch_spec": {"symbol": "mbs_tall_opt", "block": [256, 1, 1], "grid_expr": ["ceildiv(N, 64)", "ceildiv(M, 128)", 1], "shared_bytes_expr": 16384},
                    "change_summary": "Ablation test.",
                }],
            })
            evaluator = SimulatedEvaluatorBackend(speedups_by_call=[{"M02": 1.10, "L04": 1.25}])
            with tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp) / f"run_{arm}"
                run_hip_multishape_campaign(
                    task_key="matmul_bias_silu_v1",
                    out_dir=run_dir,
                    dispatcher=dispatcher,
                    evaluator=evaluator,
                    compiler=MockHipccBackend(),
                    arm=arm,
                    max_rounds=1,
                )
                audit = audit_hip_campaign(run_dir)
                self.assertTrue(audit["passed"])

                # Inject leakage into Judge request.json and verify fail-closed rejection
                j_req = run_dir / "round-1/judge/request.json"
                j_state = run_dir / "round-1/judge/request-state.json"
                leaked = j_req.read_text(encoding="utf-8") + ' "vgpr_count": 96'
                j_req.write_text(leaked, encoding="utf-8")
                import hashlib
                st = json.loads(j_state.read_text(encoding="utf-8"))
                st["request_sha256"] = hashlib.sha256(j_req.read_bytes()).hexdigest()
                j_state.write_text(json.dumps(st), encoding="utf-8")
                with self.assertRaises(ValueError):
                    audit_hip_campaign(run_dir)


if __name__ == "__main__":
    unittest.main()
