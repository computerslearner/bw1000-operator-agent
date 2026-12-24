"""Unit tests for the complete 10-operator gfx936 library, skeleton agent, and fail-closed auditor."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Mapping

from agent.hip_skeleton_agent import (
    ABLATION_ARMS,
    ALL_SCHEMAS,
    GateOutcome,
    LLMCallResult,
    _write_json,
    run_ablation_suite,
    validate_xgrammar_schema,
)
from analysis.hip_skeleton_audit import audit_ablation_suite, audit_skeleton_campaign
from optimization.hip_gfx936_library import SKELETON_CATALOG, instantiate_skeleton
from optimization.hip_multishape import HIPRegimeVariant, MultiShapePortfolio, partition_task_shapes
from optimization.hip_seed_extractor import build_task_abi_contract
from optimization.hip_verifier import preflight_hip_variant
from optimization.shape_registry import load_shape_spec, task_shapes


class _FakeTransport:
    """Deterministic mock LLM transport recording SHA-256 receipts cleanly."""

    def invoke(
        self,
        *,
        role: str,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        schema: Mapping[str, Any],
        receipt_dir: Path,
        max_tokens: int = 4096,
    ) -> LLMCallResult:
        receipt_dir.mkdir(parents=True, exist_ok=True)
        body = {"role": role, "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": json.dumps(user_payload, sort_keys=True)}]}
        req_sha = _write_json(receipt_dir / "request.json", body)

        if role == "judge":
            parsed = {
                "target_regime_id": "wide_aligned",
                "hypothesis": "Use Wave64 kahan_f32 to avoid cross-wave barriers and FP32 drift.",
                "preferred_action": "instantiate_skeleton",
                "target_knobs_json": json.dumps({"threads_per_row": 64, "rows_per_block": 4, "vec_width": 8, "accum_mode": "fp32"}),
                "stop_early": False,
            }
        elif role == "coder":
            parsed = {
                "action": "instantiate_skeleton",
                "knobs_json": json.dumps({"threads_per_row": 64, "rows_per_block": 4, "vec_width": 8, "accum_mode": "fp32"}),
                "symbol": "",
                "hip_source": "",
                "grid_x": "",
                "grid_y": "",
                "grid_z": "",
                "block_x": 64,
                "rationale": "Test Wave64 multi-row",
            }
        elif role == "debugger":
            parsed = {
                "diagnosis": "Switch fp32 -> kahan_f32 to pass strict 1e-5 L04 drift.",
                "action": "instantiate_skeleton",
                "knobs_json": json.dumps({"threads_per_row": 64, "rows_per_block": 4, "vec_width": 8, "accum_mode": "kahan_f32"}),
                "symbol": "",
                "hip_source": "",
                "grid_x": "",
                "grid_y": "",
                "grid_z": "",
                "block_x": 64,
            }
        else:
            parsed = {
                "target_regime_id": "wide_aligned",
                "hypothesis": "Single-agent attempt with fp32.",
                "action": "instantiate_skeleton",
                "knobs_json": json.dumps({"threads_per_row": 64, "rows_per_block": 4, "vec_width": 8, "accum_mode": "fp32"}),
                "symbol": "",
                "hip_source": "",
                "grid_x": "",
                "grid_y": "",
                "grid_z": "",
                "block_x": 64,
                "stop_early": False,
            }

        resp_obj = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(parsed)}}], "usage": {"prompt_tokens": 120, "completion_tokens": 45}}
        resp_sha = _write_json(receipt_dir / "response.json", resp_obj)
        _write_json(
            receipt_dir / "request-state.json",
            {"role": role, "status": "complete", "request_sha256": req_sha, "response_sha256": resp_sha, "prompt_tokens": 120, "completion_tokens": 45},
        )
        return LLMCallResult(parsed=parsed, prompt_tokens=120, completion_tokens=45, elapsed_s=0.01, raw_text=json.dumps(parsed))


class _FakeEngine:
    def evaluate_baseline(self, portfolio: MultiShapePortfolio, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        shapes = task_shapes("reduce_sum_v1", spec=load_shape_spec("configs/thesis_dev_v2_shapes.json"))
        metrics = {r["shape_id"]: {"g0_median_us": 12.0, "pytorch_median_us": 15.0, "vs_pytorch_speedup": 1.25} for r in shapes}
        pmc = {"wide_aligned": {"kernels": [{"kernel_time_us": 12.0, "l1_stall_pct": 1.5, "l2_hit_pct": 50.0, "l2_read_amplification": 1.0, "l2_write_amplification": 1.0}]}}
        return "g0-bundle-fake", metrics, pmc

    def evaluate_candidate(
        self,
        *,
        task_key: str,
        regime_id: str,
        rows: Any,
        portfolio: MultiShapePortfolio,
        g0_bundle_id: str,
        parent_bundle_id: str,
        variant: HIPRegimeVariant,
        work_dir: Path,
        collect_pmc: bool,
    ) -> GateOutcome:
        if "USE_KAHAN = 1" not in variant.hip_source:
            return GateOutcome(
                passed=False,
                failed_stage="gate2_correctness",
                diagnostic="L04/uniform-s2026: bad=1 max_err=1.526e-5",
                numeric_precision_hint="L04 drift 1.526e-5",
            )
        return GateOutcome(
            passed=True,
            kept=True,
            isa={"vgpr_count": 19, "lds_total_bytes": 0, "v_mmac_count": 0},
            pmc={"kernels": [{"kernel_time_us": 5.0, "l1_stall_pct": 0.4, "l2_hit_pct": 20.0, "l2_read_amplification": 1.0, "l2_write_amplification": 1.0}]} if collect_pmc else None,
            statuses={r["shape_id"]: "gain" for r in rows},
            min_speedups_vs_g0={r["shape_id"]: 2.4 for r in rows},
            regime_geomean_vs_g0=2.4,
            new_bundle_id="cand-bundle-fake",
        )

    def evaluate_final(self, *, task_key: str, g0_bundle_id: str, portfolio: MultiShapePortfolio, out_dir: Path) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        shapes = task_shapes(task_key, spec=load_shape_spec("configs/thesis_dev_v2_shapes.json"))
        metrics = {}
        for r in shapes:
            sid = r["shape_id"]
            if "wide_aligned" in portfolio.variants and sid in ("M02", "L01", "L02", "L04"):
                metrics[sid] = {"g0_median_us": 5.0, "pytorch_median_us": 15.0, "vs_pytorch_speedup": 3.0}
            else:
                metrics[sid] = {"g0_median_us": 12.0, "pytorch_median_us": 15.0, "vs_pytorch_speedup": 1.25}
        return {"g0_bundle_id": g0_bundle_id, "final_bundle_id": "final-fake", "final_eval_status": "provisional_pass", "final_metrics": metrics, "holdout": {}}


class TestHipSkeletonAgentAndFullLibrary(unittest.TestCase):
    def test_all_ten_operators_skeleton_defaults_pass_gate0(self) -> None:
        spec = load_shape_spec("configs/thesis_dev_v2_shapes.json")
        self.assertEqual(len(SKELETON_CATALOG), 10)
        for task_key in sorted(SKELETON_CATALOG):
            abi = build_task_abi_contract(task_key)
            grouped = partition_task_shapes(task_key, task_shapes(task_key, spec=spec))
            gk = instantiate_skeleton(task_key, f"sk_{task_key[:10]}_def", {})
            for rid, rows in grouped.items():
                var = HIPRegimeVariant(rid, gk.hip_source, gk.launch_spec, gk.primitive_id)
                rep = preflight_hip_variant(abi, var, rows)
                self.assertTrue(rep.passed, f"{task_key}/{rid} failed Gate 0: {rep.errors}")

    def test_instantiate_skeleton_rejects_bad_knobs(self) -> None:
        with self.assertRaises(ValueError):
            instantiate_skeleton("reduce_sum_v1", "s1", {"unknown_knob": 1})
        with self.assertRaises(ValueError):
            instantiate_skeleton("reduce_sum_v1", "s2", {"accum_mode": "bf16"})

    def test_all_skeleton_agent_schemas_are_xgrammar_strict(self) -> None:
        for name, schema in ALL_SCHEMAS.items():
            self.assertEqual(validate_xgrammar_schema(schema), [], f"schema {name} invalid")

    def test_mock_four_arm_ablation_and_fail_closed_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_ablation_suite(
                task_key="reduce_sum_v1",
                arms=ABLATION_ARMS,
                rounds=1,
                max_repairs=1,
                out_dir=root,
                transport=_FakeTransport(),
                engine=_FakeEngine(),
                device_info={"runtime_index": 7, "pci_bus_id": "0000:9e:00.0"},
            )
            aud = audit_ablation_suite(root)
            self.assertEqual(aud["verdict"], "PASS")
            # Tri-role arms repair fp32 -> kahan_f32 via isolated Debugger and promote wide_aligned;
            # single_agent stops at Gate 2 without isolated Debugger!
            self.assertEqual(aud["arms"]["full_isa_pmc"]["summary"]["pass_1_5x_opt"], 4)
            self.assertEqual(aud["arms"]["wall_only"]["summary"]["pass_1_5x_opt"], 4)
            self.assertEqual(aud["arms"]["blind_hip"]["summary"]["pass_1_5x_opt"], 4)
            self.assertEqual(aud["arms"]["single_agent"]["summary"]["pass_1_5x_opt"], 0)
            self.assertEqual(aud["arms"]["full_isa_pmc"]["cost_ledger"]["debugger_requests"], 1)
            self.assertEqual(aud["arms"]["single_agent"]["cost_ledger"]["debugger_requests"], 0)

            # Tamper test: inject forbidden PMC key into blind_hip Judge request -> must fail audit!
            req_p = root / "blind_hip" / "round-1" / "judge" / "request.json"
            state_p = root / "blind_hip" / "round-1" / "judge" / "request-state.json"
            obj = json.loads(req_p.read_text(encoding="utf-8"))
            obj["messages"][-1]["content"] = json.dumps({"l2_hit_pct": 99.0})
            new_sha = _write_json(req_p, obj)
            st = json.loads(state_p.read_text(encoding="utf-8"))
            st["request_sha256"] = new_sha
            _write_json(state_p, st)
            with self.assertRaises(ValueError):
                audit_skeleton_campaign(root / "blind_hip")

    def test_v4_custom_splits_and_two_stage_patch_refine_and_audit(self) -> None:
        from agent.hip_skeleton_agent import JUDGE_SPLIT_SCHEMA, run_skeleton_campaign

        self.assertEqual(validate_xgrammar_schema(JUDGE_SPLIT_SCHEMA), [])

        class _V4Transport:
            def __init__(self) -> None:
                self.seen_patch_source = False

            def invoke(self, *, role, system_prompt, user_payload, schema, receipt_dir, max_tokens=4096):
                receipt_dir.mkdir(parents=True, exist_ok=True)
                req_sha = _write_json(receipt_dir / "request.json", {"messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": json.dumps(user_payload)}]})
                if role == "judge":
                    r_idx = user_payload["round"]
                    if r_idx == 1:
                        parsed = {
                            "target_regime_id": "wide_large_k",
                            "hypothesis": "split K>1024 so L03 tunes separately from M01",
                            "preferred_action": "instantiate_skeleton",
                            "target_knobs_json": '{"precision":"f32_mmac","bm":64,"bn":128,"bk":32,"wm":4,"wn":4,"pad_a":2,"pad_b":2,"b_layout":"transposed_vec2","pipeline":"reg_prefetch","group_m":8}',
                            "split_rule_json": '{"parent_regime":"wide_long_k","child_regime":"wide_large_k","expr":"K","op":">","threshold":1024}',
                            "stop_early": False,
                        }
                    else:
                        parsed = {
                            "target_regime_id": "wide_large_k",
                            "hypothesis": "refine promoted skeleton with custom_hip_patch",
                            "preferred_action": "custom_hip_patch",
                            "target_knobs_json": "{}",
                            "split_rule_json": "",
                            "stop_early": False,
                        }
                elif role == "coder":
                    if user_payload.get("two_stage_patch_refine") and user_payload.get("current_hip_source"):
                        self.seen_patch_source = True
                        src = user_payload["current_hip_source"].replace("GROUP_M = 8", "GROUP_M = 4")
                        parsed = {
                            "action": "custom_hip_patch",
                            "knobs_json": "{}",
                            "symbol": "sk_wide_large_r2_a0",
                            "hip_source": src,
                            "grid_x": "ceildiv(HIP_DIM_M, 64) * ceildiv(HIP_DIM_N, 128)",
                            "grid_y": "1",
                            "grid_z": "1",
                            "block_x": 1024,
                            "rationale": "tweak GROUP_M=4 in stage-2 patch",
                        }
                    else:
                        parsed = {
                            "action": "instantiate_skeleton",
                            "knobs_json": user_payload["target_knobs_json"],
                            "symbol": "",
                            "hip_source": "",
                            "grid_x": "",
                            "grid_y": "",
                            "grid_z": "",
                            "block_x": 64,
                            "rationale": "stage-1 skeleton",
                        }
                else:
                    raise AssertionError(f"unexpected role {role}")
                resp_sha = _write_json(receipt_dir / "response.json", parsed)
                _write_json(receipt_dir / "request-state.json", {"role": role, "request_sha256": req_sha, "response_sha256": resp_sha, "prompt_tokens": 100, "completion_tokens": 50})
                from agent.hip_skeleton_agent import LLMCallResult
                return LLMCallResult(parsed=parsed, prompt_tokens=100, completion_tokens=50, elapsed_s=0.01, raw_text=json.dumps(parsed))

        class _V4Engine:
            def __init__(self) -> None:
                self.calls = 0

            def evaluate_baseline(self, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("matmul_bias_silu_v1", spec=load_shape_spec("configs/thesis_dev_v2_shapes.json"))
                return "g0-fake", {r["shape_id"]: {"g0_median_us": 100.0, "pytorch_median_us": 80.0, "vs_pytorch_speedup": 0.8} for r in shapes}, {}

            def evaluate_candidate(self, *, task_key, regime_id, rows, portfolio, g0_bundle_id, parent_bundle_id, variant, work_dir, collect_pmc):
                self.calls += 1
                sp = 2.0 if self.calls == 1 else 2.5
                return GateOutcome(
                    passed=True,
                    kept=True,
                    isa={"vgpr_count": 43, "lds_total_bytes": 26112, "v_mmac_count": 256},
                    statuses={r["shape_id"]: "gain" for r in rows},
                    min_speedups_vs_g0={r["shape_id"]: sp for r in rows},
                    regime_geomean_vs_g0=sp,
                    new_bundle_id=f"b-{self.calls}",
                )

            def evaluate_final(self, *, task_key, g0_bundle_id, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("matmul_bias_silu_v1", spec=load_shape_spec("configs/thesis_dev_v2_shapes.json"))
                return {"g0_bundle_id": g0_bundle_id, "final_bundle_id": "b-2", "final_eval_status": "provisional_pass", "final_metrics": {r["shape_id"]: {"g0_median_us": 50.0, "pytorch_median_us": 80.0, "vs_pytorch_speedup": 1.6} for r in shapes}, "holdout": {}}

        with tempfile.TemporaryDirectory() as td:
            tr = _V4Transport()
            traj = run_skeleton_campaign(
                task_key="matmul_bias_silu_v1",
                arm="full_isa_pmc",
                rounds=2,
                max_repairs=1,
                out_dir=Path(td),
                transport=tr,
                engine=_V4Engine(),
                allow_custom_splits=True,
                enable_patch_refine=True,
                seed=42,
                temperature=0.2,
                device_info={"runtime_index": 7, "pci_bus_id": "0000:9e:00.0"},
            )
            self.assertTrue(tr.seen_patch_source)
            self.assertEqual(traj["cost_ledger"]["custom_splits_applied"], 1)
            self.assertEqual(traj["cost_ledger"]["custom_hip_attempts"], 1)
            self.assertEqual(traj["cost_ledger"]["custom_hip_promoted"], 1)
            self.assertEqual(traj["plan"]["seed"], 42)
            self.assertEqual(len(traj["portfolio"]["custom_splits"]), 1)
            aud = audit_skeleton_campaign(Path(td))
            self.assertEqual(aud["verdict"], "PASS")


if __name__ == "__main__":
    unittest.main()
