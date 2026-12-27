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

    def test_v5_slot_patch_markers_guards_and_debugger_repair(self) -> None:
        from agent.hip_skeleton_agent import (
            CODER_SLOT_SCHEMA,
            DEBUGGER_SLOT_SCHEMA,
            LLMCallResult,
            run_skeleton_campaign,
        )
        from optimization.hip_gfx936_library import (
            SKELETON_CATALOG,
            apply_slot_patch,
            extract_slots,
            instantiate_skeleton,
        )
        from optimization.hip_seed_extractor import build_task_abi_contract
        from optimization.hip_verifier import preflight_hip_variant

        self.assertEqual(validate_xgrammar_schema(CODER_SLOT_SCHEMA), [])
        self.assertEqual(validate_xgrammar_schema(DEBUGGER_SLOT_SCHEMA), [])

        # All 10 skeletons have valid balanced @SLOT markers, round-trip identically, and pass Gate 0 preflight
        loaded = load_shape_spec("configs/thesis_dev_v2_shapes.json")
        for tk in sorted(SKELETON_CATALOG):
            gk = instantiate_skeleton(tk, f"{tk}_slot_chk", {})
            slots = extract_slots(gk.hip_source)
            self.assertTrue(slots, f"{tk} should expose at least one @SLOT")
            for sid, info in slots.items():
                self.assertEqual(apply_slot_patch(gk.hip_source, sid, info["body"]), gk.hip_source)
            abi = build_task_abi_contract(tk, shape_spec="configs/thesis_dev_v2_shapes.json")
            rows = task_shapes(tk, spec=loaded)
            from optimization.hip_multishape import HIPRegimeVariant
            var = HIPRegimeVariant(regime_id="chk", hip_source=gk.hip_source, launch_spec=gk.launch_spec, primitive_id=gk.primitive_id)
            self.assertTrue(preflight_hip_variant(abi, var, rows[:1]).passed, f"{tk} failed preflight")

        # Security guards on apply_slot_patch
        silu_src = instantiate_skeleton("silu_fp16_dev_v1", "silu_guard", {}).hip_source
        for bad_code in (
            'extern "C" __global__ void hacked() {}',
            "return __shfl_xor_sync(0xffffffff, v, 1);",
            "// @END_SLOT:SILU_MATH\nreturn v;",
            "float hlk_f16_to_f32(__half x) { return 0.0f; }",
            "",
        ):
            with self.assertRaises(ValueError):
                apply_slot_patch(silu_src, "SILU_MATH", bad_code)

        # End-to-end v5 campaign: R1 skeleton -> R2 forbidden slot_patch -> isolated Debugger repairs to exp2f -> promoted
        class _V5Transport:
            def __init__(self) -> None:
                self.seen_slot_mode = False
                self.seen_debugger_slot = False
                self.parent_symbol = ""

            def invoke(self, *, role, system_prompt, user_payload, schema, receipt_dir, max_tokens=4096):
                receipt_dir.mkdir(parents=True, exist_ok=True)
                req_sha = _write_json(
                    receipt_dir / "request.json",
                    {"messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": json.dumps(user_payload)}]},
                )
                if role == "judge":
                    r_idx = user_payload["round"]
                    parsed = {
                        "target_regime_id": "large_streaming",
                        "hypothesis": "vectorize then replace expf with exp2f in SILU_MATH slot" if r_idx == 2 else "enable uint4",
                        "preferred_action": "instantiate_skeleton",
                        "target_knobs_json": '{"block_threads":256,"vec_width":8,"items_per_thread":4}' if r_idx == 1 else "{}",
                        "stop_early": False,
                    }
                elif role == "coder":
                    if user_payload.get("slot_patch_mode"):
                        self.seen_slot_mode = True
                        self.assert_slots = user_payload.get("editable_slots")
                        parsed = {
                            "action": "slot_patch",
                            "knobs_json": "{}",
                            "slot_id": "SILU_MATH",
                            "replacement_code": "return __shfl_xor_sync(0xffffffff, v, 1);",
                            "rationale": "intentionally bad CUDA token to verify guard + debugger",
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
                elif role == "debugger":
                    self.seen_debugger_slot = (schema is DEBUGGER_SLOT_SCHEMA) and bool(user_payload.get("editable_slots"))
                    parsed = {
                        "diagnosis": "remove CUDA __shfl_xor_sync and use gfx936-native exp2f",
                        "action": "slot_patch",
                        "knobs_json": "{}",
                        "slot_id": "SILU_MATH",
                        "replacement_code": "const float LOG2E = 1.4426950408889634f;\n    return v / (1.0f + exp2f(-v * LOG2E));",
                    }
                else:
                    raise AssertionError(f"unexpected role {role}")
                resp_sha = _write_json(receipt_dir / "response.json", parsed)
                _write_json(receipt_dir / "request-state.json", {"role": role, "request_sha256": req_sha, "response_sha256": resp_sha, "prompt_tokens": 90, "completion_tokens": 40})
                return LLMCallResult(parsed=parsed, prompt_tokens=90, completion_tokens=40, elapsed_s=0.01, raw_text=json.dumps(parsed))

        class _V5Engine:
            def __init__(self) -> None:
                self.calls = 0
                self.launch_symbols: list[str] = []
                self.patched_sources: list[str] = []

            def evaluate_baseline(self, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("silu_fp16_dev_v1", spec=loaded)
                return "g0-silu", {r["shape_id"]: {"g0_median_us": 200.0, "pytorch_median_us": 500.0, "vs_pytorch_speedup": 2.5} for r in shapes}, {}

            def evaluate_candidate(self, *, task_key, regime_id, rows, portfolio, g0_bundle_id, parent_bundle_id, variant, work_dir, collect_pmc):
                self.calls += 1
                self.launch_symbols.append(variant.launch_spec.symbol)
                self.patched_sources.append(variant.hip_source)
                sp = 2.0 if self.calls == 1 else 2.6
                return GateOutcome(
                    passed=True,
                    kept=True,
                    isa={"vgpr_count": 24, "lds_total_bytes": 0},
                    statuses={r["shape_id"]: "gain" for r in rows},
                    min_speedups_vs_g0={r["shape_id"]: sp for r in rows},
                    regime_geomean_vs_g0=sp,
                    new_bundle_id=f"silu-b-{self.calls}",
                )

            def evaluate_final(self, *, task_key, g0_bundle_id, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("silu_fp16_dev_v1", spec=loaded)
                return {"g0_bundle_id": g0_bundle_id, "final_bundle_id": "silu-b-2", "final_eval_status": "provisional_pass", "final_metrics": {r["shape_id"]: {"g0_median_us": 80.0, "pytorch_median_us": 500.0, "vs_pytorch_speedup": 6.25} for r in shapes}, "holdout": {}}

        with tempfile.TemporaryDirectory() as td:
            tr = _V5Transport()
            eng = _V5Engine()
            traj = run_skeleton_campaign(
                task_key="silu_fp16_dev_v1",
                arm="full_isa_pmc",
                rounds=2,
                max_repairs=1,
                out_dir=Path(td),
                transport=tr,
                engine=eng,
                enable_slot_patch=True,
                seed=101,
                temperature=0.2,
                device_info={"runtime_index": 5, "pci_bus_id": "0000:b8:00.0"},
            )
            self.assertTrue(tr.seen_slot_mode)
            self.assertTrue(tr.seen_debugger_slot)
            self.assertEqual(traj["plan"]["system"], "hip_skeleton_agent_v5")
            self.assertEqual(traj["cost_ledger"]["skeleton_attempts"], 1)
            self.assertEqual(traj["cost_ledger"]["slot_patch_attempts"], 2)
            self.assertEqual(traj["cost_ledger"]["slot_patch_promoted"], 1)
            self.assertEqual(traj["cost_ledger"]["gate0_failures"], 1)
            # Launch symbol locked verbatim across skeleton -> slot_patch
            self.assertEqual(eng.launch_symbols[0], eng.launch_symbols[1])
            self.assertIn("exp2f(-v * LOG2E)", eng.patched_sources[1])
            self.assertIn(f"extern \"C\" __global__ void __launch_bounds__(256) {eng.launch_symbols[0]}", eng.patched_sources[1])
            aud = audit_skeleton_campaign(Path(td))
            self.assertEqual(aud["verdict"], "PASS")

    def test_v6_unified_from_scratch_generation_repair_optimize_and_audit(self) -> None:
        from agent.hip_skeleton_agent import (
            GEN_CODER_SCHEMA,
            GEN_DEBUGGER_SCHEMA,
            LLMCallResult,
            run_skeleton_campaign,
        )

        self.assertEqual(validate_xgrammar_schema(GEN_CODER_SCHEMA), [])
        self.assertEqual(validate_xgrammar_schema(GEN_DEBUGGER_SCHEMA), [])
        loaded = load_shape_spec("configs/thesis_dev_v2_shapes.json")

        good_c0_src = (
            'extern "C" __global__ void silu_fp16_dev_v1_c0_hip(\n'
            "    const __half* __restrict__ x,\n"
            "    __half* __restrict__ output\n"
            ") {\n"
            "    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
            "    if (i < static_cast<size_t>(HIP_NUMEL)) {\n"
            "        float v = __half2float(x[i]);\n"
            "        output[i] = __float2half_rn(v / (1.0f + expf(-v)));\n"
            "    }\n"
            "}\n"
        )

        class _V6Transport:
            def __init__(self) -> None:
                self.roles_seen: list[str] = []

            def invoke(self, *, role, system_prompt, user_payload, schema, receipt_dir, max_tokens=4096):
                self.roles_seen.append(role)
                receipt_dir.mkdir(parents=True, exist_ok=True)
                req_sha = _write_json(
                    receipt_dir / "request.json",
                    {"messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": json.dumps(user_payload)}]},
                )
                if role == "gen_coder":
                    # Intentionally emit invalid '/' in grid_x_expr so isolated gen_debugger repairs it
                    parsed = {
                        "hypothesis": "naive scalar silu from scratch",
                        "symbol": "silu_fp16_dev_v1_c0_hip",
                        "hip_source": good_c0_src,
                        "block_x": 256,
                        "block_y": 1,
                        "block_z": 1,
                        "grid_x_expr": "(HIP_NUMEL + 255) / 256",
                        "grid_y_expr": "1",
                        "grid_z_expr": "1",
                        "shared_bytes_expr": "0",
                    }
                elif role == "gen_debugger":
                    parsed = {
                        "diagnosis": "replace disallowed '/' with ceildiv(HIP_NUMEL, 256)",
                        "symbol": "silu_fp16_dev_v1_c0_hip",
                        "hip_source": good_c0_src,
                        "block_x": 256,
                        "block_y": 1,
                        "block_z": 1,
                        "grid_x_expr": "ceildiv(HIP_NUMEL, 256)",
                        "grid_y_expr": "1",
                        "grid_z_expr": "1",
                        "shared_bytes_expr": "0",
                    }
                elif role == "judge":
                    r_idx = user_payload["round"]
                    parsed = {
                        "target_regime_id": "large_streaming",
                        "hypothesis": "vectorize then slot_patch exp2f",
                        "preferred_action": "instantiate_skeleton" if r_idx == 1 else "slot_patch",
                        "target_knobs_json": '{"block_threads":256,"vec_width":8,"items_per_thread":4}' if r_idx == 1 else "{}",
                        "stop_early": False,
                    }
                elif role == "coder":
                    if user_payload.get("slot_patch_mode"):
                        parsed = {
                            "action": "slot_patch",
                            "knobs_json": "{}",
                            "slot_id": "SILU_MATH",
                            "replacement_code": "return v / (1.0f + exp2f(-v * 1.4426950408889634f));",
                            "rationale": "use gfx936 exp2f",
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
                _write_json(receipt_dir / "request-state.json", {"role": role, "request_sha256": req_sha, "response_sha256": resp_sha, "prompt_tokens": 80, "completion_tokens": 30})
                return LLMCallResult(parsed=parsed, prompt_tokens=80, completion_tokens=30, elapsed_s=0.01, raw_text=json.dumps(parsed))

        class _V6Engine:
            def __init__(self) -> None:
                self.calls = 0
                self.gen_checks = 0
                self.baseline_portfolio = None

            def validate_generated_c0(self, *, task_key, rows, variant, work_dir):
                from optimization.hip_seed_extractor import build_task_abi_contract
                from optimization.hip_verifier import preflight_hip_variant

                self.gen_checks += 1
                abi = build_task_abi_contract(task_key, shape_spec="configs/thesis_dev_v2_shapes.json")
                g0 = preflight_hip_variant(abi, variant, rows)
                if not g0.passed:
                    return GateOutcome(passed=False, failed_stage="gate0_preflight", diagnostic=json.dumps(g0.errors))
                return GateOutcome(passed=True, kept=True, isa={"vgpr_count": 12, "lds_total_bytes": 0})

            def evaluate_baseline(self, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                self.baseline_portfolio = portfolio
                shapes = task_shapes("silu_fp16_dev_v1", spec=loaded)
                return "c0-bundle-0", {r["shape_id"]: {"g0_median_us": 200.0, "pytorch_median_us": 500.0, "vs_pytorch_speedup": 2.5} for r in shapes}, {}

            def evaluate_candidate(self, *, task_key, regime_id, rows, portfolio, g0_bundle_id, parent_bundle_id, variant, work_dir, collect_pmc):
                self.calls += 1
                sp = 2.0 if self.calls == 1 else 2.4
                return GateOutcome(
                    passed=True,
                    kept=True,
                    isa={"vgpr_count": 24, "lds_total_bytes": 0},
                    statuses={r["shape_id"]: "gain" for r in rows},
                    min_speedups_vs_g0={r["shape_id"]: sp for r in rows},
                    regime_geomean_vs_g0=sp,
                    new_bundle_id=f"v6-b-{self.calls}",
                )

            def evaluate_final(self, *, task_key, g0_bundle_id, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("silu_fp16_dev_v1", spec=loaded)
                return {"g0_bundle_id": g0_bundle_id, "final_bundle_id": "v6-b-2", "final_eval_status": "provisional_pass", "final_metrics": {r["shape_id"]: {"g0_median_us": 85.0, "pytorch_median_us": 500.0, "vs_pytorch_speedup": 5.88} for r in shapes}, "holdout": {}}

        with tempfile.TemporaryDirectory() as td:
            tr = _V6Transport()
            eng = _V6Engine()
            traj = run_skeleton_campaign(
                task_key="silu_fp16_dev_v1",
                arm="full_isa_pmc",
                rounds=2,
                max_repairs=1,
                out_dir=Path(td),
                transport=tr,
                engine=eng,
                enable_slot_patch=True,
                from_scratch=True,
                gen_max_repairs=2,
                seed=201,
                temperature=0.2,
                device_info={"runtime_index": 5, "pci_bus_id": "0000:b8:00.0"},
            )
            self.assertEqual(traj["plan"]["system"], "hip_skeleton_agent_v6_unified")
            self.assertEqual(eng.baseline_portfolio.g0_candidate_id, "generated_c0_from_scratch")
            self.assertIn("__default__", eng.baseline_portfolio.variants)
            self.assertEqual(traj["summary"]["baseline_origin"], "generated_c0_from_scratch")
            self.assertEqual(traj["summary"]["gen_status"], "passed")
            self.assertEqual(traj["summary"]["gen_passed_attempt"], 2)
            self.assertNotIn("__default__", traj["summary"]["promoted_regimes"])
            self.assertEqual(traj["cost_ledger"]["gen_coder_requests"], 1)
            self.assertEqual(traj["cost_ledger"]["gen_debugger_requests"], 1)
            self.assertEqual(traj["cost_ledger"]["gen_attempts"], 2)
            self.assertEqual(traj["cost_ledger"]["slot_patch_promoted"], 1)
            self.assertEqual(traj["cost_ledger"]["total_requests"], 6)
            aud = audit_skeleton_campaign(Path(td))
            self.assertEqual(aud["verdict"], "PASS")
            self.assertEqual(aud["receipts_verified"], 6)

    def test_round0_debugger_truncation_writes_generation_failed_trajectory(self) -> None:
        from agent.hip_skeleton_agent import run_skeleton_campaign

        generated_src = (
            'extern "C" __global__ void silu_fp16_dev_v1_c0_hip('
            'const __half* x, __half* output) { output[0] = x[0]; }\n'
        )

        class _TruncatedDebuggerTransport:
            def invoke(self, *, role, system_prompt, user_payload, schema, receipt_dir, max_tokens=4096):
                receipt_dir.mkdir(parents=True, exist_ok=True)
                if role == "gen_debugger":
                    raise ValueError("model_output_truncated for role=gen_debugger (4096 tokens)")
                if role != "gen_coder":
                    raise AssertionError(f"unexpected role {role}")
                parsed = {
                    "hypothesis": "invalid generated source",
                    "symbol": "silu_fp16_dev_v1_c0_hip",
                    "hip_source": generated_src,
                    "block_x": 256,
                    "block_y": 1,
                    "block_z": 1,
                    "grid_x_expr": "(HIP_NUMEL + 255) / 256",
                    "grid_y_expr": "1",
                    "grid_z_expr": "1",
                    "shared_bytes_expr": "0",
                }
                return LLMCallResult(parsed=parsed, prompt_tokens=10, completion_tokens=10, elapsed_s=0.01, raw_text=json.dumps(parsed))

        class _FailingGenerationEngine:
            def validate_generated_c0(self, **kwargs):
                return GateOutcome(passed=False, failed_stage="gate0_preflight", diagnostic="invalid grid expression")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            traj = run_skeleton_campaign(
                task_key="silu_fp16_dev_v1",
                arm="full_isa_pmc",
                rounds=0,
                max_repairs=0,
                out_dir=root,
                transport=_TruncatedDebuggerTransport(),
                engine=_FailingGenerationEngine(),
                from_scratch=True,
                gen_max_repairs=1,
            )
            self.assertEqual(traj["summary"]["gen_status"], "failed")
            self.assertEqual(traj["final_eval"]["final_eval_status"], "generation_failed")
            self.assertTrue((root / "trajectory.json").is_file())
            self.assertEqual(traj["cost_ledger"]["gen_debugger_requests"], 0)
            self.assertEqual(traj["cost_ledger"]["gen_attempts"], 2)

    def test_v61_medium_aligned_vs_large_streaming_split(self) -> None:
        from optimization.hip_multishape import classify_operator_shape, partition_task_shapes
        from optimization.shape_registry import load_shape_spec, task_shapes

        spec = load_shape_spec("configs/thesis_dev_v2_shapes.json")
        sw_grouped = partition_task_shapes("swiglu_fp16_v1", task_shapes("swiglu_fp16_v1", spec=spec))
        self.assertEqual(sorted(sw_grouped.keys()), ["decode_tiny", "large_streaming", "medium_aligned", "unaligned_tail"])
        self.assertEqual([r["shape_id"] for r in sw_grouped["medium_aligned"]], ["M01", "M02", "M03"])
        self.assertEqual([r["shape_id"] for r in sw_grouped["large_streaming"]], ["L01", "L02", "L03", "L04"])

        ew_med = classify_operator_shape("silu_fp16_dev_v1", [65536])
        ew_lrg = classify_operator_shape("silu_fp16_dev_v1", [4194304])
        self.assertEqual(ew_med["regime_id"], "medium_aligned")
        self.assertEqual(ew_lrg["regime_id"], "large_streaming")

    def test_v61_dual_baseline_pareto_conflict_and_split(self) -> None:
        from agent.hip_skeleton_agent import GateOutcome, LLMCallResult, _write_json, run_skeleton_campaign
        from optimization.shape_registry import load_shape_spec, task_shapes

        loaded = load_shape_spec("configs/thesis_dev_v2_shapes.json")

        class _ConflictTransport:
            def __init__(self) -> None:
                self.saw_conflict_in_r3 = False

            def invoke(self, *, role, system_prompt, user_payload, schema, receipt_dir, max_tokens=4096):
                receipt_dir.mkdir(parents=True, exist_ok=True)
                req_sha = _write_json(receipt_dir / "request.json", {"role": role, "payload": user_payload})
                if role == "judge":
                    r_idx = user_payload["round"]
                    if r_idx == 3:
                        for rv in user_payload["regimes"]:
                            if rv["regime_id"] == "large_streaming" and rv.get("conflict_signal"):
                                self.saw_conflict_in_r3 = True
                    split_json = (
                        '{"parent_regime":"large_streaming","child_regime":"large_xl","expr":"NUMEL","op":">","threshold":6000000}'
                        if r_idx == 3
                        else ""
                    )
                    parsed = {
                        "target_regime_id": "large_xl" if r_idx == 3 else "large_streaming",
                        "hypothesis": "test pareto conflict then split",
                        "preferred_action": "instantiate_skeleton",
                        "target_knobs_json": '{"block_threads":256,"vec_width":8,"items_per_thread":2}',
                        "split_rule_json": split_json,
                        "stop_early": False,
                    }
                else:
                    parsed = {
                        "action": "instantiate_skeleton",
                        "knobs_json": '{"block_threads":256,"vec_width":8,"items_per_thread":2}',
                        "symbol": "",
                        "hip_source": "",
                        "grid_x": "",
                        "grid_y": "",
                        "grid_z": "",
                        "block_x": 64,
                        "rationale": "test",
                    }
                resp_sha = _write_json(receipt_dir / "response.json", parsed)
                _write_json(receipt_dir / "request-state.json", {"role": role, "request_sha256": req_sha, "response_sha256": resp_sha, "prompt_tokens": 50, "completion_tokens": 20})
                return LLMCallResult(parsed=parsed, prompt_tokens=50, completion_tokens=20, elapsed_s=0.01, raw_text=json.dumps(parsed))

        class _ConflictEngine:
            def __init__(self) -> None:
                self.calls = 0

            def evaluate_baseline(self, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("swiglu_fp16_v1", spec=loaded)
                return "g0-0", {r["shape_id"]: {"g0_median_us": 100.0, "pytorch_median_us": 200.0, "vs_pytorch_speedup": 2.0} for r in shapes}, {}

            def evaluate_candidate(self, *, task_key, regime_id, rows, portfolio, g0_bundle_id, parent_bundle_id, variant, work_dir, collect_pmc):
                self.calls += 1
                sids = [r["shape_id"] for r in rows]
                if self.calls == 1:
                    return GateOutcome(
                        passed=True, kept=True,
                        statuses={s: "gain" for s in sids},
                        min_speedups_vs_g0={s: 2.0 for s in sids},
                        regime_geomean_vs_g0=2.0,
                        new_bundle_id="b-1",
                    )
                if self.calls == 2:
                    # Dual-baseline Pareto conflict vs parent: L01/L04 gain, L02 regresses -> MUST block promotion!
                    return GateOutcome(
                        passed=True, kept=False,
                        statuses={"L01": "gain", "L02": "loss", "L03": "gain", "L04": "gain"},
                        parent_statuses={"L01": "gain", "L02": "loss", "L03": "gain", "L04": "gain"},
                        min_speedups_vs_parent={"L01": 1.20, "L02": 0.94, "L03": 1.15, "L04": 1.13},
                        regime_geomean_vs_parent=1.10,
                        conflict_signal={"baseline": "parent", "gain_shapes": ["L01", "L03", "L04"], "loss_shapes": ["L02"], "recommendation": "split_regime"},
                        new_bundle_id="b-2",
                    )
                return GateOutcome(
                    passed=True, kept=True,
                    statuses={s: "gain" for s in sids},
                    min_speedups_vs_g0={s: 2.3 for s in sids},
                    regime_geomean_vs_g0=2.3,
                    new_bundle_id="b-3",
                )

            def evaluate_final(self, *, task_key, g0_bundle_id, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("swiglu_fp16_v1", spec=loaded)
                return {"g0_bundle_id": g0_bundle_id, "final_bundle_id": "b-3", "final_eval_status": "provisional_pass", "final_metrics": {r["shape_id"]: {"g0_median_us": 45.0, "pytorch_median_us": 200.0, "vs_pytorch_speedup": 4.44} for r in shapes}, "holdout": {}}

        with tempfile.TemporaryDirectory() as td:
            tr = _ConflictTransport()
            eng = _ConflictEngine()
            traj = run_skeleton_campaign(
                task_key="swiglu_fp16_v1",
                arm="full_isa_pmc",
                rounds=3,
                max_repairs=0,
                out_dir=Path(td),
                transport=tr,
                engine=eng,
                allow_custom_splits=True,
                max_custom_splits=1,
            )
            self.assertTrue(tr.saw_conflict_in_r3)
            self.assertEqual(traj["cost_ledger"]["pareto_conflicts"], 1)
            self.assertEqual(traj["cost_ledger"]["custom_splits_applied"], 1)
            self.assertEqual(traj["cost_ledger"]["gate3_rejected"], 1)
            self.assertIn("large_xl", traj["summary"]["promoted_regimes"])

    def test_v61_cooldown_redirect_and_adaptive_rounds(self) -> None:
        from agent.hip_skeleton_agent import (
            GateOutcome,
            LLMCallResult,
            _write_json,
            compute_adaptive_rounds,
            run_skeleton_campaign,
        )
        from optimization.shape_registry import load_shape_spec, task_shapes

        self.assertEqual(compute_adaptive_rounds(3), 6)
        self.assertEqual(compute_adaptive_rounds(4), 8)
        self.assertEqual(compute_adaptive_rounds(5), 9)
        self.assertEqual(compute_adaptive_rounds(6), 10)

        loaded = load_shape_spec("configs/thesis_dev_v2_shapes.json")

        class _StubbornJudgeTransport:
            def invoke(self, *, role, system_prompt, user_payload, schema, receipt_dir, max_tokens=4096):
                receipt_dir.mkdir(parents=True, exist_ok=True)
                req_sha = _write_json(receipt_dir / "request.json", {"role": role})
                if role == "judge":
                    # Stubbornly keeps picking decode_short even after 2 consecutive failures
                    parsed = {
                        "target_regime_id": "decode_short",
                        "hypothesis": "stubborn pick",
                        "preferred_action": "instantiate_skeleton",
                        "target_knobs_json": '{"threads_per_row":64,"rows_per_block":1,"vec_width":8,"accum_mode":"fp32"}',
                        "stop_early": False,
                    }
                else:
                    parsed = {
                        "action": "instantiate_skeleton",
                        "knobs_json": '{"threads_per_row":64,"rows_per_block":1,"vec_width":8,"accum_mode":"fp32"}',
                        "symbol": "",
                        "hip_source": "",
                        "grid_x": "",
                        "grid_y": "",
                        "grid_z": "",
                        "block_x": 64,
                        "rationale": "try",
                    }
                resp_sha = _write_json(receipt_dir / "response.json", parsed)
                _write_json(receipt_dir / "request-state.json", {"role": role, "request_sha256": req_sha, "response_sha256": resp_sha, "prompt_tokens": 40, "completion_tokens": 20})
                return LLMCallResult(parsed=parsed, prompt_tokens=40, completion_tokens=20, elapsed_s=0.01, raw_text=json.dumps(parsed))

        class _CooldownEngine:
            def evaluate_baseline(self, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("reduce_sum_v1", spec=loaded)
                return "g0-0", {r["shape_id"]: {"g0_median_us": 50.0, "pytorch_median_us": 60.0, "vs_pytorch_speedup": 1.2} for r in shapes}, {}

            def evaluate_candidate(self, *, task_key, regime_id, rows, portfolio, g0_bundle_id, parent_bundle_id, variant, work_dir, collect_pmc):
                if regime_id == "decode_short":
                    return GateOutcome(passed=True, kept=False, statuses={r["shape_id"]: "flat" for r in rows}, min_speedups_vs_g0={r["shape_id"]: 1.0 for r in rows}, regime_geomean_vs_g0=1.0)
                return GateOutcome(passed=True, kept=True, statuses={r["shape_id"]: "gain" for r in rows}, min_speedups_vs_g0={r["shape_id"]: 2.0 for r in rows}, regime_geomean_vs_g0=2.0, new_bundle_id=f"b-{regime_id}")

            def evaluate_final(self, *, task_key, g0_bundle_id, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("reduce_sum_v1", spec=loaded)
                return {"g0_bundle_id": g0_bundle_id, "final_bundle_id": "b-final", "final_eval_status": "provisional_pass", "final_metrics": {r["shape_id"]: {"g0_median_us": 25.0, "pytorch_median_us": 60.0, "vs_pytorch_speedup": 2.4} for r in shapes}, "holdout": {}}

        with tempfile.TemporaryDirectory() as td:
            traj = run_skeleton_campaign(
                task_key="reduce_sum_v1",
                arm="full_isa_pmc",
                rounds=0,  # adaptive rounds: 5 regimes -> 9 rounds
                max_repairs=0,
                out_dir=Path(td),
                transport=_StubbornJudgeTransport(),
                engine=_CooldownEngine(),
                cooldown_failures=2,
            )
            self.assertEqual(traj["plan"]["rounds"], 9)
            self.assertTrue(traj["plan"]["adaptive_rounds"])
            self.assertGreaterEqual(traj["cost_ledger"]["cooldown_redirects"], 1)
            self.assertTrue(any(r != "decode_short" for r in traj["summary"]["promoted_regimes"]))

    def test_v62_target_gap_no_leak_reconfirm_and_split_bonus(self) -> None:
        from agent.hip_skeleton_agent import (
            GateOutcome,
            LLMCallResult,
            SYSTEM_JUDGE,
            _write_json,
            build_judge_payload,
            run_skeleton_campaign,
        )
        from optimization.hip_gfx936_library import describe_skeleton_for_task
        from optimization.shape_registry import load_shape_spec, task_shapes

        # Prompt must not hard-bias Judge toward kahan_f32 or any 1.5x threshold, and reduce_sum default must be fp32
        self.assertNotIn("kahan_f32", SYSTEM_JUDGE)
        self.assertNotIn("1.5", SYSTEM_JUDGE)
        self.assertNotIn("unmet_1_5x", SYSTEM_JUDGE)
        self.assertEqual(describe_skeleton_for_task("reduce_sum_v1")["defaults"]["accum_mode"], "fp32")

        # Continuous headroom fields (no fixed 1.5x cutoff) appear cleanly by arm with ZERO leakage
        rs_state = {
            "wide_aligned": {
                "promoted_count": 1,
                "consecutive_failures": 0,
                "shape_timings": {"L01": {"g0_median_us": 40.0, "vs_pytorch_speedup": 1.2}},
                "isa": {"isa_flags": ["UNVECTORIZED_GLOBAL_LOAD"]},
                "pmc": {"l1_stall_pct": 8.0, "l2_hit_pct": 30.0, "l2_read_amplification": 2.0, "l2_write_amplification": 1.0},
            },
            "saturated": {
                "promoted_count": 2,
                "consecutive_failures": 0,
                "shape_timings": {"S01": {"g0_median_us": 10.0, "vs_pytorch_speedup": 4.0}},
                "isa": {"isa_flags": []},
                "pmc": {"l1_stall_pct": 0.5, "l2_hit_pct": 95.0, "l2_read_amplification": 1.0, "l2_write_amplification": 1.0},
            },
        }
        grouped = {
            "wide_aligned": [{"shape_id": "L01", "values": [128, 4096]}],
            "saturated": [{"shape_id": "S01", "values": [1, 128]}],
        }
        hist = [
            {"round": 1, "regime_id": "wide_aligned", "outcome": "promoted", "regime_geomean_vs_parent": 1.25},
            {"round": 2, "regime_id": "saturated", "outcome": "promoted", "regime_geomean_vs_parent": 1.005},
        ]
        p_full = build_judge_payload(arm="full_isa_pmc", task_key="reduce_sum_v1", round_idx=3, max_rounds=6, grouped_shapes=grouped, regime_state=rs_state, history=hist)
        p_wall = build_judge_payload(arm="wall_only", task_key="reduce_sum_v1", round_idx=3, max_rounds=6, grouped_shapes=grouped, regime_state=rs_state, history=hist)
        p_blind = build_judge_payload(arm="blind_hip", task_key="reduce_sum_v1", round_idx=3, max_rounds=6, grouped_shapes=grouped, regime_state=rs_state, history=hist)
        w_full = next(r for r in p_full["regimes"] if r["regime_id"] == "wide_aligned")
        s_full = next(r for r in p_full["regimes"] if r["regime_id"] == "saturated")
        self.assertNotIn("unmet_1_5x_shapes", w_full)
        self.assertEqual(w_full["max_median_us"], 40.0)
        self.assertEqual(w_full["total_median_us"], 40.0)
        self.assertEqual(w_full["est_time_share_pct"], 80.0)
        self.assertEqual(w_full["min_est_vs_pytorch"], 1.2)
        self.assertEqual(w_full["optimization_headroom"]["tier"], "high")
        self.assertEqual(s_full["optimization_headroom"]["tier"], "low")
        self.assertIn("diminishing_returns", s_full["optimization_headroom"]["reasons"])
        self.assertNotIn("optimization_headroom", p_wall["regimes"][0])
        self.assertNotIn("optimization_headroom", p_blind["regimes"][0])
        self.assertNotIn("max_median_us", p_blind["regimes"][0])
        self.assertNotIn("total_median_us", p_blind["regimes"][0])
        self.assertNotIn("min_est_vs_pytorch", p_blind["regimes"][0])
        self.assertNotIn("est_time_share_pct", p_blind["regimes"][0])

        # Split-aware adaptive round bonus (+2 capped at 12) + reconfirmed counter
        loaded = load_shape_spec("configs/thesis_dev_v2_shapes.json")

        class _BonusTransport:
            def invoke(self, *, role, system_prompt, user_payload, schema, receipt_dir, max_tokens=4096):
                receipt_dir.mkdir(parents=True, exist_ok=True)
                req_sha = _write_json(receipt_dir / "request.json", {"role": role})
                if role == "judge":
                    r_idx = user_payload["round"]
                    sp = '{"parent_regime":"wide_long_k","child_regime":"wide_large_k","expr":"K","op":">","threshold":1024}' if r_idx == 1 else ""
                    parsed = {
                        "target_regime_id": "large_square",
                        "hypothesis": "bonus test",
                        "preferred_action": "instantiate_skeleton",
                        "target_knobs_json": '{"bm":64,"bn":64,"bk":32,"wm":4,"wn":4,"precision":"f16_mmac","b_layout":"transposed_vec4","pad_a":4,"pad_b":4,"pipeline":"reg_prefetch","group_m":8}',
                        "split_rule_json": sp,
                        "stop_early": r_idx >= 12,
                    }
                else:
                    parsed = {
                        "action": "instantiate_skeleton",
                        "knobs_json": '{"bm":64,"bn":64,"bk":32,"wm":4,"wn":4,"precision":"f16_mmac","b_layout":"transposed_vec4","pad_a":4,"pad_b":4,"pipeline":"reg_prefetch","group_m":8}',
                        "symbol": "",
                        "hip_source": "",
                        "grid_x": "",
                        "grid_y": "",
                        "grid_z": "",
                        "block_x": 64,
                        "rationale": "ok",
                    }
                resp_sha = _write_json(receipt_dir / "response.json", parsed)
                _write_json(receipt_dir / "request-state.json", {"role": role, "request_sha256": req_sha, "response_sha256": resp_sha, "prompt_tokens": 30, "completion_tokens": 15})
                return LLMCallResult(parsed=parsed, prompt_tokens=30, completion_tokens=15, elapsed_s=0.01, raw_text=json.dumps(parsed))

        class _BonusEngine:
            def __init__(self) -> None:
                self.n = 0

            def evaluate_baseline(self, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("matmul_v1", spec=loaded)
                return "g0-0", {r["shape_id"]: {"g0_median_us": 100.0, "pytorch_median_us": 120.0, "vs_pytorch_speedup": 1.2} for r in shapes}, {}

            def evaluate_candidate(self, *, task_key, regime_id, rows, portfolio, g0_bundle_id, parent_bundle_id, variant, work_dir, collect_pmc):
                self.n += 1
                return GateOutcome(
                    passed=True,
                    kept=(self.n == 1),
                    statuses={r["shape_id"]: "gain" if self.n == 1 else "flat" for r in rows},
                    min_speedups_vs_g0={r["shape_id"]: 2.0 if self.n == 1 else 1.0 for r in rows},
                    regime_geomean_vs_g0=2.0 if self.n == 1 else 1.0,
                    reconfirmed=(self.n == 1),
                    new_bundle_id=f"b-{self.n}",
                )

            def evaluate_final(self, *, task_key, g0_bundle_id, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("matmul_v1", spec=loaded)
                return {"g0_bundle_id": g0_bundle_id, "final_bundle_id": "b-1", "final_eval_status": "provisional_pass", "final_metrics": {r["shape_id"]: {"g0_median_us": 50.0, "pytorch_median_us": 120.0, "vs_pytorch_speedup": 2.4} for r in shapes}, "holdout": {}}

        with tempfile.TemporaryDirectory() as td:
            traj = run_skeleton_campaign(
                task_key="matmul_v1",
                arm="full_isa_pmc",
                rounds=0,  # 6 regimes -> 10R, +2 split bonus -> 12R
                max_repairs=0,
                out_dir=Path(td),
                transport=_BonusTransport(),
                engine=_BonusEngine(),
                allow_custom_splits=True,
                max_custom_splits=1,
            )
            self.assertEqual(traj["plan"]["rounds"], 12)
            self.assertEqual(traj["cost_ledger"]["gate3_reconfirm_retries"], 1)

    def test_responses_api_transport_and_audit_no_secret_leak(self) -> None:
        from unittest.mock import patch
        from agent.hip_skeleton_agent import OpenAIResponsesTransport
        from analysis.hip_skeleton_audit import _verify_receipt_dir

        class _FakeResp:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            def read(self) -> bytes:
                return self._payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        captured = {}

        def _fake_urlopen(req, timeout=300):
            captured["url"] = req.full_url
            captured["auth"] = req.get_header("Authorization")
            captured["actor"] = req.get_header("X-openai-actor-authorization")
            captured["body"] = json.loads(req.data.decode("utf-8"))
            reply = {
                "status": "completed",
                "usage": {"input_tokens": 11, "output_tokens": 7, "output_tokens_details": {"reasoning_tokens": 3}},
                "output": [{"type": "message", "content": [{"type": "output_text", "text": '{"ok": true}'}]}],
            }
            return _FakeResp(json.dumps(reply).encode("utf-8"))

        with tempfile.TemporaryDirectory() as td, patch.dict("os.environ", {"TEST_RESP_KEY": "secret-do-not-save"}), patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            tr = OpenAIResponsesTransport(
                base_url="http://example.invalid/v1",
                model="gpt-6.2-sol",
                reasoning_effort="high",
                api_key_env="TEST_RESP_KEY",
                extra_headers={"x-openai-actor-authorization": "local-image-extension"},
            )
            res = tr.invoke(
                role="judge",
                system_prompt="Return JSON",
                user_payload={"round": 1},
                schema={"type": "object", "additionalProperties": False, "required": ["ok"], "properties": {"ok": {"type": "boolean"}}},
                receipt_dir=Path(td),
                max_tokens=4096,
            )
            self.assertEqual(res.parsed, {"ok": True})
            self.assertEqual(res.prompt_tokens, 11)
            self.assertEqual(res.completion_tokens, 7)
            self.assertEqual(captured["url"], "http://example.invalid/v1/responses")
            self.assertEqual(captured["auth"], "Bearer secret-do-not-save")
            self.assertEqual(captured["actor"], "local-image-extension")
            self.assertEqual(captured["body"]["reasoning"], {"effort": "high"})
            # Secret MUST NEVER appear in receipts
            for name in ("request.json", "request-state.json", "response.json"):
                self.assertNotIn("secret-do-not-save", (Path(td) / name).read_text(encoding="utf-8"))
            ver = _verify_receipt_dir(Path(td))
            self.assertEqual(ver["prompt_tokens"], 11)
            self.assertEqual(ver["completion_tokens"], 7)
            self.assertIn('"round": 1', ver["user_text"])

    def test_v7_single_regime_mode_mod_expr_and_pilot_holdout(self) -> None:
        from optimization.hip_gfx936_library import make_add_relu_hip
        from optimization.hip_multishape import (
            HIPRegimeVariant,
            classify_operator_shape,
            eval_nonneg_int,
            initialize_portfolio_from_generated_hip,
            partition_task_shapes,
            synthesize_candidate_files,
        )
        from optimization.hip_seed_extractor import build_task_abi_contract
        from optimization.shape_registry import load_shape_spec, task_shapes

        # 1. Review Focus #3: ast.Mod valid + zero/negative divisor rejection
        self.assertEqual(eval_nonneg_int("N % 8", {"N": 1003}), 3)
        self.assertEqual(eval_nonneg_int("N % 8", {"N": 1024}), 0)
        with self.assertRaises(ValueError):
            eval_nonneg_int("N % 0", {"N": 1003})
        with self.assertRaises(ValueError):
            eval_nonneg_int("N % -8", {"N": 1003})

        # 2. Single-regime root + chained custom splits including modulo odd-tail
        rs_shapes = task_shapes("reduce_sum_v1", spec=load_shape_spec("configs/thesis_dev_v2_shapes.json"))
        root_grouped = partition_task_shapes("reduce_sum_v1", rs_shapes, regime_mode="single")
        self.assertEqual(list(root_grouped.keys()), ["all_shapes"])
        self.assertEqual(len(root_grouped["all_shapes"]), 10)

        splits = [
            {"parent_regime": "all_shapes", "child_regime": "odd_tail", "expr": "N % 8", "op": ">=", "threshold": 1},
            {"parent_regime": "all_shapes", "child_regime": "short_row", "expr": "N", "op": "<=", "threshold": 256},
        ]
        split_grouped = partition_task_shapes("reduce_sum_v1", rs_shapes, custom_splits=splits, regime_mode="single")
        self.assertEqual({r["shape_id"] for r in split_grouped["odd_tail"]}, {"M04"})
        self.assertEqual({r["shape_id"] for r in split_grouped["short_row"]}, {"S01", "S02", "M03"})

        # 3. Review Focus #5: portfolio metadata persists regime_mode='single' & routes v7 pilot holdout cleanly
        h_spec = load_shape_spec("configs/hip_v7_pilot_holdout_v1.json")
        h_tasks = {t["task_key"] for t in h_spec["tasks"]}
        self.assertEqual(
            h_tasks,
            {"add_relu_fp16_v1", "reduce_sum_v1", "layernorm_compat_v1", "matmul_v1", "matmul_bias_silu_v1"},
        )
        ar_abi = build_task_abi_contract("add_relu_fp16_v1")
        k0 = make_add_relu_hip(symbol="ar_c0", block_threads=256, vec_width=8, items_per_thread=1)
        c0_var = HIPRegimeVariant("__default__", k0.hip_source, k0.launch_spec, k0.primitive_id)
        port = initialize_portfolio_from_generated_hip(
            "add_relu_fp16_v1", ar_abi, c0_var, shape_spec="configs/hip_v7_pilot_holdout_v1.json", regime_mode="single"
        )
        ar_splits = [{"parent_regime": "all_shapes", "child_regime": "small_numel", "expr": "NUMEL", "op": "<=", "threshold": 65536}]
        port = port.with_variant(
            HIPRegimeVariant("small_numel", k0.hip_source, k0.launch_spec, k0.primitive_id),
            extra_splits=ar_splits,
        )
        files = synthesize_candidate_files(port)
        self.assertIn("'regime_mode': 'single'", files["hip_portfolio_config.py"].decode("utf-8"))
        self.assertIn('regime_mode=PORTFOLIO_META.get("regime_mode", "prior")', files["generated.py"].decode("utf-8"))
        # Verify unseen holdout H01/H02 route cleanly under single mode
        h_ar = task_shapes("add_relu_fp16_v1", spec=h_spec)
        r_h01 = classify_operator_shape("add_relu_fp16_v1", h_ar[0]["values"], custom_splits=ar_splits, regime_mode="single")
        r_h02 = classify_operator_shape("add_relu_fp16_v1", h_ar[1]["values"], custom_splits=ar_splits, regime_mode="single")
        self.assertEqual(r_h01["regime_id"], "all_shapes")
        self.assertEqual(r_h02["regime_id"], "all_shapes")
        # Verify runner.task_registry registers hip_v7_pilot_holdout_v1.json for all 5 pilot tasks
        from runner.task_registry import get_task_adapter
        for tk in ("add_relu_fp16_v1", "reduce_sum_v1", "layernorm_compat_v1", "matmul_v1", "matmul_bias_silu_v1"):
            ad = get_task_adapter(tk)
            self.assertEqual(len(ad.contract_hash("configs/hip_v7_pilot_holdout_v1.json")), 64)
            cases_loaded, _ = ad.load_contract("all", shape_spec="configs/hip_v7_pilot_holdout_v1.json")
            self.assertGreaterEqual(len(cases_loaded), 2)

    def test_v7_tiered_slot_gating_lock_reset_and_jitter_protection(self) -> None:
        from agent.hip_skeleton_agent import (
            GateOutcome,
            LLMCallResult,
            _write_json,
            run_skeleton_campaign,
        )
        from optimization.shape_registry import load_shape_spec, task_shapes

        loaded = load_shape_spec("configs/thesis_dev_v2_shapes.json")
        judge_seen_slots: dict[int, list[str]] = {}
        judge_seen_tried: dict[int, list[dict]] = {}
        judge_seen_cf: dict[int, int] = {}
        eval_calls: list[tuple[str, str]] = []

        sk1 = '{"bm":64,"bn":64,"bk":32,"wm":2,"wn":2,"precision":"f16_mmac","b_layout":"transposed_vec4","pad_a":4,"pad_b":4,"pipeline":"reg_prefetch","group_m":8}'
        sk2 = '{"bm":128,"bn":128,"bk":32,"wm":4,"wn":4,"precision":"f16_mmac","b_layout":"transposed_vec4","pad_a":4,"pad_b":4,"pipeline":"double_buffer","group_m":8}'
        sk3 = '{"bm":64,"bn":128,"bk":32,"wm":2,"wn":4,"precision":"f16_mmac","b_layout":"transposed_vec4","pad_a":4,"pad_b":4,"pipeline":"reg_prefetch","group_m":8}'

        class _GateTransport:
            def __init__(self) -> None:
                self.cur_round = 0

            def invoke(self, *, role, system_prompt, user_payload, schema, receipt_dir, max_tokens=4096):
                receipt_dir.mkdir(parents=True, exist_ok=True)
                req_sha = _write_json(receipt_dir / "request.json", {"role": role})
                if role == "judge":
                    r_idx = int(user_payload["round"])
                    self.cur_round = r_idx
                    lsq = next(r for r in user_payload["regimes"] if r["regime_id"] == "large_square")
                    judge_seen_slots[r_idx] = [s["slot_id"] for s in lsq.get("editable_slots", [])]
                    mcf = next(r for r in user_payload["regimes"] if r["regime_id"] == "medium_cu_fill")
                    judge_seen_tried[r_idx] = list(mcf.get("already_tried_knobs", []))
                    judge_seen_cf[r_idx] = int(mcf.get("consecutive_failures", 0))
                    if r_idx in (1, 2, 3, 4, 5, 6, 7):
                        target = "large_square"
                    else:
                        target = "medium_cu_fill"
                    parsed = {
                        "target_regime_id": target,
                        "hypothesis": f"round {r_idx}",
                        "preferred_action": "slot_patch" if r_idx in (2, 3, 4, 6) else "instantiate_skeleton",
                        "target_knobs_json": sk1 if r_idx == 1 else (sk2 if r_idx == 5 else sk3),
                        "stop_early": False,
                    }
                else:
                    r_idx = self.cur_round
                    rid = user_payload["regime_id"]
                    if rid == "large_square" and r_idx == 1:
                        parsed = {"action": "instantiate_skeleton", "knobs_json": sk1, "slot_id": "", "replacement_code": "", "symbol": "", "hip_source": "", "grid_x": "", "grid_y": "", "grid_z": "", "block_x": 64, "rationale": "sk1"}
                    elif rid == "large_square" and r_idx == 2:
                        # Review Focus #4: hallucinate locked GEMM_EPILOGUE when skeleton_attempts==1
                        parsed = {"action": "slot_patch", "knobs_json": "{}", "slot_id": "GEMM_EPILOGUE", "replacement_code": "return hlk_f32_to_f16_rn(acc_val);", "symbol": "", "hip_source": "", "grid_x": "", "grid_y": "", "grid_z": "", "block_x": 64, "rationale": "hallucinated locked epilogue"}
                    elif rid == "large_square" and r_idx in (3, 4):
                        parsed = {"action": "slot_patch", "knobs_json": "{}", "slot_id": "GEMM_K_LOOP_SCHEDULE", "replacement_code": f"// core attempt {r_idx}\nif (k_full_tiles > 0) {{ prefetch_ab(0); commit_ab(0); __syncthreads(); for (int kt = 0; kt < k_full_tiles; ++kt) {{ compute_tile(0); __syncthreads(); }} }}", "symbol": "", "hip_source": "", "grid_x": "", "grid_y": "", "grid_z": "", "block_x": 64, "rationale": "core"}
                    elif rid == "large_square" and r_idx == 5:
                        parsed = {"action": "instantiate_skeleton", "knobs_json": sk2, "slot_id": "", "replacement_code": "", "symbol": "", "hip_source": "", "grid_x": "", "grid_y": "", "grid_z": "", "block_x": 64, "rationale": "sk2 reset"}
                    elif rid == "large_square" and r_idx == 6:
                        parsed = {"action": "slot_patch", "knobs_json": "{}", "slot_id": "GEMM_EPILOGUE", "replacement_code": "return __float2half_rn(acc_val);", "symbol": "", "hip_source": "", "grid_x": "", "grid_y": "", "grid_z": "", "block_x": 64, "rationale": "epilogue once"}
                    elif rid == "large_square" and r_idx == 7:
                        parsed = {"action": "instantiate_skeleton", "knobs_json": sk3, "slot_id": "", "replacement_code": "", "symbol": "", "hip_source": "", "grid_x": "", "grid_y": "", "grid_z": "", "block_x": 64, "rationale": "sk3"}
                    else:
                        parsed = {"action": "instantiate_skeleton", "knobs_json": sk1, "slot_id": "", "replacement_code": "", "symbol": "", "hip_source": "", "grid_x": "", "grid_y": "", "grid_z": "", "block_x": 64, "rationale": "jitter test"}
                resp_sha = _write_json(receipt_dir / "response.json", parsed)
                _write_json(receipt_dir / "request-state.json", {"role": role, "request_sha256": req_sha, "response_sha256": resp_sha, "prompt_tokens": 20, "completion_tokens": 10})
                return LLMCallResult(parsed=parsed, prompt_tokens=20, completion_tokens=10, elapsed_s=0.01, raw_text=json.dumps(parsed))

        class _GateEngine:
            def evaluate_baseline(self, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("matmul_v1", spec=loaded)
                return "g0-0", {r["shape_id"]: {"g0_median_us": 100.0, "pytorch_median_us": 120.0, "vs_pytorch_speedup": 1.2} for r in shapes}, {}

            def evaluate_candidate(self, *, task_key, regime_id, rows, portfolio, g0_bundle_id, parent_bundle_id, variant, work_dir, collect_pmc):
                eval_calls.append((regime_id, variant.primitive_id))
                if regime_id == "large_square":
                    if "+slot:" in variant.primitive_id:
                        return GateOutcome(passed=True, kept=False, parent_statuses={r["shape_id"]: "flat" for r in rows}, min_speedups_vs_parent={r["shape_id"]: 1.0 for r in rows}, regime_geomean_vs_parent=1.0)
                    sp = round(2.0 + 0.5 * len(eval_calls), 2)
                    return GateOutcome(passed=True, kept=True, statuses={r["shape_id"]: "gain" for r in rows}, min_speedups_vs_g0={r["shape_id"]: sp for r in rows}, regime_geomean_vs_g0=sp, new_bundle_id=f"b-{len(eval_calls)}")
                # Unpromoted medium_cu_fill: high-gain unstable after reconfirm
                return GateOutcome(
                    passed=True,
                    kept=False,
                    statuses={r["shape_id"]: "unstable" for r in rows},
                    min_speedups_vs_g0={r["shape_id"]: 2.4 for r in rows},
                    regime_geomean_vs_g0=2.4,
                    reconfirmed=True,
                )

            def evaluate_final(self, *, task_key, g0_bundle_id, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("matmul_v1", spec=loaded)
                return {"g0_bundle_id": g0_bundle_id, "final_bundle_id": "b-final", "final_eval_status": "provisional_pass", "final_metrics": {r["shape_id"]: {"g0_median_us": 50.0, "pytorch_median_us": 120.0, "vs_pytorch_speedup": 2.4} for r in shapes}, "holdout": {}}

        with tempfile.TemporaryDirectory() as td:
            traj = run_skeleton_campaign(
                task_key="matmul_v1",
                arm="full_isa_pmc",
                rounds=10,
                max_repairs=0,
                out_dir=Path(td),
                transport=_GateTransport(),
                engine=_GateEngine(),
                enable_slot_patch=True,
                cooldown_failures=4,
            )
            # R2: after 1 skeleton on GEMM, only GEMM_K_LOOP_SCHEDULE unlocked (GEMM_EPILOGUE omitted)
            self.assertEqual(judge_seen_slots[2], ["GEMM_K_LOOP_SCHEDULE"])
            # Review Focus #4: hallucinated locked GEMM_EPILOGUE rejected at Gate 0 before engine evaluation
            r2_att = traj["rounds"][1]["attempts"][0]
            self.assertEqual(r2_att["failed_stage"], "gate0_slot_locked")
            self.assertIn("locked", r2_att["diagnostic"].lower())
            self.assertFalse(any("GEMM_EPILOGUE" in pid and rid == "large_square" for rid, pid in eval_calls[:2]))
            # R5: after 2 core slot failures (R3, R4), GEMM_K_LOOP_SCHEDULE locked -> editable_slots empty
            self.assertEqual(judge_seen_slots[5], [])
            # R6: after promoting sk2 (skeleton_attempts==2), slot_failures reset -> both core and epilogue unlocked
            self.assertEqual(set(judge_seen_slots[6]), {"GEMM_K_LOOP_SCHEDULE", "GEMM_EPILOGUE"})
            # R7: after 1 epilogue failure in R6, GEMM_EPILOGUE locked immediately while core remains open
            self.assertEqual(judge_seen_slots[7], ["GEMM_K_LOOP_SCHEDULE"])
            # R8 -> R9: first jitter strike on unpromoted medium_cu_fill spared from cooldown & NOT added to tried_knobs
            self.assertEqual(judge_seen_cf[9], 0)
            self.assertEqual(judge_seen_tried[9], [])
            # R9 -> R10: 2nd consecutive jitter strike is NOT spared -> consecutive_failures increments to 1
            self.assertEqual(judge_seen_cf[10], 1)
            self.assertEqual(len(judge_seen_tried[10]), 1)
            self.assertEqual(traj["cost_ledger"]["jitter_spared_retries"], 1)

    def test_v7_single_regime_autosplit_parent_inheritance_and_budget(self) -> None:
        from agent.hip_skeleton_agent import (
            GateOutcome,
            LLMCallResult,
            _write_json,
            run_skeleton_campaign,
        )
        from optimization.shape_registry import load_shape_spec, task_shapes

        loaded = load_shape_spec("configs/thesis_dev_v2_shapes.json")
        captured_judge_payloads: list[dict] = []
        captured_portfolios: list = []

        class _AutoSplitTransport:
            def __init__(self) -> None:
                self.cur_round = 0

            def invoke(self, *, role, system_prompt, user_payload, schema, receipt_dir, max_tokens=4096):
                receipt_dir.mkdir(parents=True, exist_ok=True)
                req_sha = _write_json(receipt_dir / "request.json", {"role": role})
                if role == "gen_coder":
                    parsed = {
                        "symbol": "add_relu_v7_c0",
                        "hip_source": (
                            'extern "C" __global__ void add_relu_v7_c0(const __half* __restrict__ a, const __half* __restrict__ b, __half* __restrict__ output) {\n'
                            "    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                            "    if (i < static_cast<size_t>(HIP_NUMEL)) {\n"
                            "        __half s = hlk_f32_to_f16_rn(hlk_f16_to_f32(a[i]) + hlk_f16_to_f32(b[i]));\n"
                            "        output[i] = (hlk_f16_to_f32(s) > 0.0f) ? s : __float2half_rn(0.0f);\n"
                            "    }\n"
                            "}\n"
                        ),
                        "grid_x": "ceildiv(HIP_NUMEL, 256)",
                        "grid_y": "1",
                        "grid_z": "1",
                        "block_x": 256,
                        "shared_bytes_expr": "0",
                        "rationale": "c0",
                    }
                elif role == "judge":
                    captured_judge_payloads.append(user_payload)
                    r_idx = int(user_payload["round"])
                    self.cur_round = r_idx
                    sp = '{"parent_regime":"all_shapes","child_regime":"small_numel","expr":"NUMEL","op":"<=","threshold":65536}' if r_idx == 3 else ""
                    target = "small_numel" if r_idx >= 3 else "all_shapes"
                    parsed = {
                        "target_regime_id": target,
                        "hypothesis": f"r{r_idx}",
                        "preferred_action": "instantiate_skeleton",
                        "target_knobs_json": '{"block_threads":256,"vec_width":8,"items_per_thread":2}' if r_idx == 1 else '{"block_threads":64,"vec_width":8,"items_per_thread":1}',
                        "split_rule_json": sp,
                        "stop_early": r_idx >= 4,
                    }
                else:
                    r_idx = self.cur_round
                    kn = '{"block_threads":256,"vec_width":8,"items_per_thread":2}' if r_idx == 1 else ('{"block_threads":512,"vec_width":8,"items_per_thread":4}' if r_idx == 2 else '{"block_threads":64,"vec_width":8,"items_per_thread":1}')
                    parsed = {"action": "instantiate_skeleton", "knobs_json": kn, "slot_id": "", "replacement_code": "", "symbol": "", "hip_source": "", "grid_x": "", "grid_y": "", "grid_z": "", "block_x": 64, "rationale": "ok"}
                resp_sha = _write_json(receipt_dir / "response.json", parsed)
                _write_json(receipt_dir / "request-state.json", {"role": role, "request_sha256": req_sha, "response_sha256": resp_sha, "prompt_tokens": 25, "completion_tokens": 12})
                return LLMCallResult(parsed=parsed, prompt_tokens=25, completion_tokens=12, elapsed_s=0.01, raw_text=json.dumps(parsed))

        class _AutoSplitEngine:
            def __init__(self) -> None:
                self.n = 0
                self.rereg = 0

            def validate_generated_c0(self, *, task_key, rows, variant, work_dir):
                return GateOutcome(passed=True, kept=True, isa={"isa_flags": []})

            def register_portfolio(self, portfolio):
                self.rereg += 1
                captured_portfolios.append(portfolio)
                return f"b-reg-{self.rereg}"

            def evaluate_baseline(self, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("add_relu_fp16_v1", spec=loaded)
                return "c0-0", {r["shape_id"]: {"g0_median_us": 40.0, "pytorch_median_us": 80.0, "vs_pytorch_speedup": 2.0} for r in shapes}, {}

            def evaluate_candidate(self, *, task_key, regime_id, rows, portfolio, g0_bundle_id, parent_bundle_id, variant, work_dir, collect_pmc):
                self.n += 1
                if self.n == 1:
                    return GateOutcome(passed=True, kept=True, statuses={r["shape_id"]: "gain" for r in rows}, min_speedups_vs_g0={r["shape_id"]: 1.8 for r in rows}, regime_geomean_vs_g0=1.8, new_bundle_id="b-1")
                if self.n == 2:
                    shape_dims = {r["shape_id"]: {"N": r["values"][0], "NUMEL": r["values"][0]} for r in rows}
                    return GateOutcome(
                        passed=True,
                        kept=False,
                        parent_statuses={r["shape_id"]: ("gain" if r["values"][0] > 65536 else "loss") for r in rows},
                        min_speedups_vs_parent={r["shape_id"]: (1.4 if r["values"][0] > 65536 else 0.85) for r in rows},
                        regime_geomean_vs_parent=1.1,
                        conflict_signal={
                            "baseline": "parent",
                            "gain_shapes": [r["shape_id"] for r in rows if r["values"][0] > 65536],
                            "loss_shapes": [r["shape_id"] for r in rows if r["values"][0] <= 65536],
                            "shape_dims": shape_dims,
                            "recommendation": "split_regime",
                        },
                    )
                return GateOutcome(passed=True, kept=True, parent_statuses={r["shape_id"]: "gain" for r in rows}, min_speedups_vs_parent={r["shape_id"]: 1.3 for r in rows}, regime_geomean_vs_parent=1.3, new_bundle_id=f"b-{self.n}")

            def evaluate_final(self, *, task_key, g0_bundle_id, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("add_relu_fp16_v1", spec=loaded)
                return {"g0_bundle_id": g0_bundle_id, "final_bundle_id": "b-final", "final_eval_status": "provisional_pass", "final_metrics": {r["shape_id"]: {"g0_median_us": 20.0, "pytorch_median_us": 80.0, "vs_pytorch_speedup": 4.0} for r in shapes}, "holdout": {"opt_status": "provisional_pass"}}

        with tempfile.TemporaryDirectory() as td:
            eng = _AutoSplitEngine()
            traj = run_skeleton_campaign(
                task_key="add_relu_fp16_v1",
                arm="full_isa_pmc",
                rounds=0,
                max_repairs=0,
                out_dir=Path(td),
                transport=_AutoSplitTransport(),
                engine=eng,
                from_scratch=True,
                regime_mode="single",
                holdout_spec="configs/hip_v7_pilot_holdout_v1.json",
                allow_custom_splits=True,
                max_custom_splits=3,
                enable_slot_patch=True,
                cooldown_failures=2,
            )
            # Started at 6 rounds, +2 after split in R3 -> 8 rounds
            self.assertEqual(traj["plan"]["regime_mode"], "single")
            self.assertEqual(traj["plan"]["holdout_spec"], "configs/hip_v7_pilot_holdout_v1.json")
            self.assertEqual(traj["plan"]["rounds"], 8)
            # R3 Judge payload saw conflict_signal with shape_dims, zero cooldown failure, and pareto_conflict_needs_split headroom
            r3_all = next(r for r in captured_judge_payloads[2]["regimes"] if r["regime_id"] == "all_shapes")
            self.assertEqual(r3_all["consecutive_failures"], 0)
            self.assertIn("shape_dims", r3_all["conflict_signal"])
            self.assertIn("pareto_conflict_needs_split", r3_all["optimization_headroom"]["reasons"])
            # Split inherited parent's promoted variant & re-registered bundle
            self.assertGreaterEqual(eng.rereg, 1)
            self.assertIn("small_numel", captured_portfolios[0].variants)
            self.assertEqual(captured_portfolios[0].regime_mode, "single")

    def test_v7_audit_and_equal_round_prefix_summary(self) -> None:
        from agent.hip_skeleton_agent import (
            GateOutcome,
            LLMCallResult,
            _write_json,
            run_skeleton_campaign,
        )
        from analysis.hip_skeleton_audit import audit_skeleton_campaign
        from analysis.hip_thesis_summary import compute_prefix_geomean_vs_c0
        from optimization.shape_registry import load_shape_spec, task_shapes

        loaded = load_shape_spec("configs/thesis_dev_v2_shapes.json")

        class _V7AuditTransport:
            def __init__(self) -> None:
                self.cur_round = 0

            def invoke(self, *, role, system_prompt, user_payload, schema, receipt_dir, max_tokens=4096):
                receipt_dir.mkdir(parents=True, exist_ok=True)
                req_sha = _write_json(receipt_dir / "request.json", {"role": role, "input": json.dumps(user_payload)})
                if role == "judge":
                    r_idx = int(user_payload["round"])
                    self.cur_round = r_idx
                    sp_json = (
                        '{"parent_regime":"all_shapes","child_regime":"small_numel","expr":"NUMEL","op":"<=","threshold":65536}'
                        if r_idx == 3
                        else ""
                    )
                    target = "small_numel" if r_idx >= 7 else "all_shapes"
                    parsed = {
                        "target_regime_id": target,
                        "hypothesis": f"r{r_idx}",
                        "preferred_action": "slot_patch" if r_idx == 2 else "instantiate_skeleton",
                        "target_knobs_json": '{"vec_width":8,"block_threads":256,"items_per_thread":2}' if r_idx == 1 else '{"vec_width":1,"block_threads":128,"items_per_thread":1}',
                        "split_rule_json": sp_json,
                        "stop_early": False,
                    }
                else:
                    r_idx = self.cur_round
                    if r_idx == 1:
                        parsed = {"action": "instantiate_skeleton", "knobs_json": '{"vec_width":8,"block_threads":256,"items_per_thread":2}', "slot_id": "", "replacement_code": "", "symbol": "", "hip_source": "", "grid_x": "", "grid_y": "", "grid_z": "", "block_x": 64, "rationale": "r1 skel"}
                    elif r_idx == 2:
                        parsed = {"action": "slot_patch", "knobs_json": "{}", "slot_id": "ELEMENTWISE_MAIN_LOOP", "replacement_code": "for (int64_t idx = base; idx < total; idx += stride) { float v = __half2float(a[idx]) + __half2float(b[idx]); out[idx] = __float2half_rn(v > 0.0f ? v : 0.0f); }", "symbol": "", "hip_source": "", "grid_x": "", "grid_y": "", "grid_z": "", "block_x": 64, "rationale": "r2 core slot"}
                    else:
                        parsed = {"action": "instantiate_skeleton", "knobs_json": '{"vec_width":1,"block_threads":128,"items_per_thread":1}', "slot_id": "", "replacement_code": "", "symbol": "", "hip_source": "", "grid_x": "", "grid_y": "", "grid_z": "", "block_x": 64, "rationale": f"r{r_idx} skel"}
                resp_sha = _write_json(receipt_dir / "response.json", parsed)
                _write_json(receipt_dir / "request-state.json", {"role": role, "request_sha256": req_sha, "response_sha256": resp_sha, "prompt_tokens": 15, "completion_tokens": 8})
                return LLMCallResult(parsed=parsed, prompt_tokens=15, completion_tokens=8, elapsed_s=0.01, raw_text=json.dumps(parsed))

        class _V7AuditEngine:
            def __init__(self) -> None:
                self.call_n = 0

            def register_portfolio(self, portfolio) -> str:
                return f"reg-{self.call_n}"

            def evaluate_baseline(self, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("add_relu_fp16_v1", spec=loaded)
                return "g0-0", {r["shape_id"]: {"g0_median_us": 50.0, "pytorch_median_us": 100.0, "vs_pytorch_speedup": 2.0} for r in shapes}, {}

            def evaluate_candidate(self, *, task_key, regime_id, rows, portfolio, g0_bundle_id, parent_bundle_id, variant, work_dir, collect_pmc):
                self.call_n += 1
                if self.call_n == 1:
                    return GateOutcome(passed=True, kept=True, statuses={r["shape_id"]: "gain" for r in rows}, min_speedups_vs_g0={r["shape_id"]: 2.0 for r in rows}, regime_geomean_vs_g0=2.0, new_bundle_id="b-1")
                if self.call_n == 2:
                    return GateOutcome(passed=True, kept=True, parent_statuses={r["shape_id"]: "gain" for r in rows}, min_speedups_vs_parent={r["shape_id"]: 1.25 for r in rows}, regime_geomean_vs_parent=1.25, new_bundle_id="b-2")
                if regime_id == "small_numel" and self.call_n == 7:
                    return GateOutcome(passed=True, kept=True, parent_statuses={r["shape_id"]: "gain" for r in rows}, min_speedups_vs_parent={r["shape_id"]: 2.0 for r in rows}, regime_geomean_vs_parent=2.0, new_bundle_id="b-7")
                return GateOutcome(passed=True, kept=False, parent_statuses={r["shape_id"]: "flat" for r in rows}, min_speedups_vs_parent={r["shape_id"]: 1.0 for r in rows}, regime_geomean_vs_parent=1.0)

            def evaluate_final(self, *, task_key, g0_bundle_id, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("add_relu_fp16_v1", spec=loaded)
                return {"g0_bundle_id": g0_bundle_id, "final_bundle_id": "b-7", "final_eval_status": "provisional_pass", "final_metrics": {r["shape_id"]: {"g0_median_us": 10.0 if r["shape_id"] in ("S01", "S02") else 20.0, "pytorch_median_us": 100.0, "vs_pytorch_speedup": 10.0 if r["shape_id"] in ("S01", "S02") else 5.0} for r in shapes}, "holdout": {"opt_status": "provisional_pass"}}

        with tempfile.TemporaryDirectory() as td:
            traj = run_skeleton_campaign(
                task_key="add_relu_fp16_v1",
                arm="full_isa_pmc",
                rounds=0,
                max_repairs=0,
                out_dir=Path(td),
                transport=_V7AuditTransport(),
                engine=_V7AuditEngine(),
                regime_mode="single",
                holdout_spec="configs/hip_v7_pilot_holdout_v1.json",
                allow_custom_splits=True,
                enable_slot_patch=True,
                cooldown_failures=5,
            )
            self.assertEqual(traj["cost_ledger"]["core_slot_promoted"], 1)
            aud = audit_skeleton_campaign(td)
            self.assertEqual(aud["verdict"], "PASS")
            self.assertEqual(aud["regime_mode"], "single")
            self.assertEqual(len(aud["holdout_routes"]), 2)
            self.assertTrue(all(r["routed_variant"] for r in aud["holdout_routes"]))

            # Equal-round prefix replay matches exact promotions <= max_round (NUMEL <= 65536 splits 5 shapes)
            self.assertAlmostEqual(compute_prefix_geomean_vs_c0(traj, 1), 2.0, places=3)
            self.assertAlmostEqual(compute_prefix_geomean_vs_c0(traj, 2), 2.5, places=3)
            self.assertAlmostEqual(compute_prefix_geomean_vs_c0(traj, 6), 2.5, places=3)
            self.assertAlmostEqual(compute_prefix_geomean_vs_c0(traj, 8), 3.5355, places=3)

            # Secret-leak detection fails closed if a bearer token appears in any receipt
            leaked_req = next(Path(td).rglob("request.json"))
            raw = json.loads(leaked_req.read_text(encoding="utf-8"))
            raw["leaked"] = "sk-0123456789abcdef0123456789abcdef"
            req_bytes = (json.dumps(raw, indent=2) + "\n").encode("utf-8")
            leaked_req.write_bytes(req_bytes)
            import hashlib
            st_p = leaked_req.parent / "request-state.json"
            st_obj = json.loads(st_p.read_text(encoding="utf-8"))
            st_obj["request_sha256"] = hashlib.sha256(req_bytes).hexdigest()
            st_p.write_text(json.dumps(st_obj, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                audit_skeleton_campaign(td)

    def test_v7_final_review_fixes_regression(self) -> None:
        """Regression tests for all 4 Important findings from final whole-branch review."""
        from agent.hip_skeleton_agent import (
            GateOutcome,
            LLMCallResult,
            _write_json,
            run_ablation_suite,
            run_skeleton_campaign,
        )
        from analysis.hip_skeleton_audit import audit_skeleton_campaign
        from optimization.hip_gfx936_library import make_add_relu_hip
        from optimization.hip_multishape import HIPRegimeVariant
        from optimization.hip_v7_preflight import preflight_hip_variant_v7
        from optimization.shape_registry import load_shape_spec, task_shapes

        # 1) analysis/hip_skeleton_audit.py: portfolio=None (generation_failed) must NOT crash
        #    and must return a non-PASS verdict while still enforcing secret-leak detection.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plan = {
                "schema_version": 1,
                "system": "hip_skeleton_agent_v6_unified",
                "task_key": "reduce_sum_v1",
                "arm": "full_isa_pmc",
                "regime_mode": "single",
                "holdout_spec": "configs/hip_v7_pilot_holdout_v1.json",
                "rounds": 6,
            }
            traj_failed = {
                "plan": plan,
                "portfolio": None,
                "g0_bundle_id": None,
                "final_eval": {"final_eval_status": "generation_failed", "final_metrics": {}, "holdout": {}},
                "summary": {"gen_status": "failed"},
                "cost_ledger": {"total_requests": 0, "prompt_tokens": 0, "completion_tokens": 0},
                "rounds": [],
            }
            _write_json(root / "campaign_plan.json", plan)
            _write_json(root / "trajectory.json", traj_failed)
            aud_fail = audit_skeleton_campaign(root)
            self.assertEqual(aud_fail["verdict"], "GENERATION_FAILED")
            self.assertEqual(aud_fail["holdout_routes"], [])
            # Secret leak check must still run even when portfolio is None
            traj_failed["summary"]["leak"] = "sk-0123456789abcdef0123456789abcdef"
            _write_json(root / "trajectory.json", traj_failed)
            with self.assertRaises(ValueError):
                audit_skeleton_campaign(root)

        # 2) optimization/hip_v7_preflight.py: `// note /*` must NOT swallow subsequent real dim hardcode
        from optimization.hip_gfx936_library import make_reduce_sum_hip
        from optimization.hip_v7_preflight import _strip_launch_and_thread_constants
        rs_abi = build_task_abi_contract("reduce_sum_v1")
        rs_shapes = task_shapes("reduce_sum_v1", spec=load_shape_spec("configs/thesis_dev_v2_shapes.json"))
        rs_k = make_reduce_sum_hip(symbol="rs_tricky", threads_per_row=512, rows_per_block=1, vec_width=8, accum_mode="fp32")
        tricky_src = rs_k.hip_source.replace(
            "if (row >= HIP_DIM_M)",
            "// note /* start\n    if (row >= 512 || row >= HIP_DIM_M) /* close */",
            1,
        )
        self.assertIn("512", _strip_launch_and_thread_constants(tricky_src))
        tricky_var = HIPRegimeVariant("all_shapes", tricky_src, rs_k.launch_spec, "tricky")
        rep = preflight_hip_variant_v7(rs_abi, tricky_var, rs_shapes)
        self.assertFalse(rep.passed)
        self.assertTrue(any(e.get("code") == "SINGLE_SHAPE_HARDCODED_DIMENSION" for e in rep.errors))

        # 3) run_ablation_suite forwards regime_mode="single" to shared Round-0 baseline portfolio
        loaded = load_shape_spec("configs/thesis_dev_v2_shapes.json")
        seen_baseline_modes: list[str] = []

        class _SingleAblateEngine:
            def evaluate_baseline(self, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                seen_baseline_modes.append(portfolio.regime_mode)
                shapes = task_shapes("add_relu_fp16_v1", spec=loaded)
                return "g0-0", {r["shape_id"]: {"g0_median_us": 10.0, "pytorch_median_us": 20.0, "vs_pytorch_speedup": 2.0} for r in shapes}, {}

            def evaluate_candidate(self, **kw):
                rows = kw["rows"]
                return GateOutcome(passed=True, kept=False, statuses={r["shape_id"]: "flat" for r in rows}, min_speedups_vs_g0={r["shape_id"]: 1.0 for r in rows}, regime_geomean_vs_g0=1.0)

            def evaluate_final(self, **kw):
                kw["out_dir"].mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("add_relu_fp16_v1", spec=loaded)
                return {"g0_bundle_id": kw["g0_bundle_id"], "final_bundle_id": kw["g0_bundle_id"], "final_eval_status": "provisional_pass", "final_metrics": {r["shape_id"]: {"g0_median_us": 10.0, "pytorch_median_us": 20.0, "vs_pytorch_speedup": 2.0} for r in shapes}, "holdout": {}}

        class _SingleAblateTransport:
            def invoke(self, *, role, system_prompt, user_payload, schema, receipt_dir, max_tokens=4096):
                receipt_dir.mkdir(parents=True, exist_ok=True)
                req_sha = _write_json(receipt_dir / "request.json", {"role": role})
                if role == "judge":
                    parsed = {"target_regime_id": "all_shapes", "hypothesis": "h", "preferred_action": "instantiate_skeleton", "target_knobs_json": '{"block_threads":256,"vec_width":8,"items_per_thread":1}', "split_rule_json": "", "stop_early": False}
                else:
                    parsed = {"action": "instantiate_skeleton", "knobs_json": '{"block_threads":256,"vec_width":8,"items_per_thread":1}', "slot_id": "", "replacement_code": "", "symbol": "", "hip_source": "", "grid_x": "", "grid_y": "", "grid_z": "", "block_x": 64, "rationale": "r"}
                resp_sha = _write_json(receipt_dir / "response.json", parsed)
                _write_json(receipt_dir / "request-state.json", {"role": role, "request_sha256": req_sha, "response_sha256": resp_sha, "prompt_tokens": 5, "completion_tokens": 5})
                return LLMCallResult(parsed=parsed, prompt_tokens=5, completion_tokens=5, elapsed_s=0.01, raw_text=json.dumps(parsed))

        with tempfile.TemporaryDirectory() as td:
            run_ablation_suite(
                task_key="add_relu_fp16_v1",
                arms=("full_isa_pmc",),
                rounds=1,
                max_repairs=0,
                out_dir=Path(td),
                transport=_SingleAblateTransport(),
                engine=_SingleAblateEngine(),
                regime_mode="single",
            )
            self.assertEqual(seen_baseline_modes, ["single"])

        # 4) Splitting an unpromoted regime still persists portfolio.custom_splits
        class _UnpromSplitTransport:
            def invoke(self, *, role, system_prompt, user_payload, schema, receipt_dir, max_tokens=4096):
                receipt_dir.mkdir(parents=True, exist_ok=True)
                req_sha = _write_json(receipt_dir / "request.json", {"role": role})
                if role == "judge":
                    sp = '{"parent_regime":"all_shapes","child_regime":"small_numel","expr":"NUMEL","op":"<=","threshold":65536}' if int(user_payload["round"]) == 1 else ""
                    parsed = {"target_regime_id": "all_shapes", "hypothesis": "split unpromoted", "preferred_action": "instantiate_skeleton", "target_knobs_json": '{"block_threads":256,"vec_width":8,"items_per_thread":1}', "split_rule_json": sp, "stop_early": False}
                else:
                    parsed = {"action": "instantiate_skeleton", "knobs_json": '{"block_threads":256,"vec_width":8,"items_per_thread":1}', "slot_id": "", "replacement_code": "", "symbol": "", "hip_source": "", "grid_x": "", "grid_y": "", "grid_z": "", "block_x": 64, "rationale": "r"}
                resp_sha = _write_json(receipt_dir / "response.json", parsed)
                _write_json(receipt_dir / "request-state.json", {"role": role, "request_sha256": req_sha, "response_sha256": resp_sha, "prompt_tokens": 5, "completion_tokens": 5})
                return LLMCallResult(parsed=parsed, prompt_tokens=5, completion_tokens=5, elapsed_s=0.01, raw_text=json.dumps(parsed))

        with tempfile.TemporaryDirectory() as td:
            traj = run_skeleton_campaign(
                task_key="add_relu_fp16_v1",
                arm="full_isa_pmc",
                rounds=1,
                max_repairs=0,
                out_dir=Path(td),
                transport=_UnpromSplitTransport(),
                engine=_SingleAblateEngine(),
                regime_mode="single",
                allow_custom_splits=True,
                max_custom_splits=2,
            )
            self.assertEqual(traj["cost_ledger"]["custom_splits_applied"], 1)
            self.assertEqual(len(traj["portfolio"]["custom_splits"]), 1)
            self.assertEqual(traj["portfolio"]["custom_splits"][0]["child_regime"], "small_numel")

    def test_v7_deferred_minors_hardening(self) -> None:
        """Verify all 5 deferred minor review items are hardened cleanly."""
        from agent.hip_skeleton_agent import (
            GateOutcome,
            LLMCallResult,
            _write_json,
            run_skeleton_campaign,
        )
        from optimization.hip_gfx936_library import make_add_relu_hip
        from optimization.hip_multishape import (
            HIPRegimeVariant,
            classify_operator_shape,
            initialize_portfolio_from_generated_hip,
            synthesize_candidate_files,
            validate_custom_split,
        )
        from optimization.shape_registry import load_shape_spec, task_shapes

        # 1) validate_custom_split eagerly rejects syntax error & non-positive literal divisor
        with self.assertRaises(ValueError):
            validate_custom_split({"parent_regime": "all_shapes", "child_regime": "bad_mod", "expr": "N % 0", "op": ">=", "threshold": 1})
        with self.assertRaises(ValueError):
            validate_custom_split({"parent_regime": "all_shapes", "child_regime": "bad_div", "expr": "N // -4", "op": ">=", "threshold": 1})
        with self.assertRaises(ValueError):
            validate_custom_split({"parent_regime": "all_shapes", "child_regime": "bad_syn", "expr": "N + )", "op": ">=", "threshold": 1})
        # Valid modulo passes eagerly
        self.assertEqual(
            validate_custom_split({"parent_regime": "all_shapes", "child_regime": "odd_tail", "expr": "N % 8", "op": ">=", "threshold": 1})["child_regime"],
            "odd_tail",
        )

        # 2) Chained 2-split single-mode synthesized portfolio routes H01/H02 identically via generated.py metadata
        ar_abi = build_task_abi_contract("add_relu_fp16_v1")
        k0 = make_add_relu_hip(symbol="ar_chain", block_threads=256, vec_width=8, items_per_thread=1)
        c0_var = HIPRegimeVariant("__default__", k0.hip_source, k0.launch_spec, k0.primitive_id)
        port = initialize_portfolio_from_generated_hip(
            "add_relu_fp16_v1", ar_abi, c0_var, shape_spec="configs/hip_v7_pilot_holdout_v1.json", regime_mode="single"
        )
        chained_splits = [
            {"parent_regime": "all_shapes", "child_regime": "small_numel", "expr": "NUMEL", "op": "<=", "threshold": 65536},
            {"parent_regime": "all_shapes", "child_regime": "odd_tail", "expr": "N % 8", "op": ">=", "threshold": 1},
        ]
        port = port.with_variant(HIPRegimeVariant("odd_tail", k0.hip_source, k0.launch_spec, k0.primitive_id), extra_splits=chained_splits)
        files = synthesize_candidate_files(port)
        meta_ns: dict = {}
        exec(files["hip_portfolio_config.py"].decode("utf-8"), meta_ns)
        self.assertEqual(meta_ns["PORTFOLIO_META"]["regime_mode"], "single")
        h_ar = task_shapes("add_relu_fp16_v1", spec=load_shape_spec("configs/hip_v7_pilot_holdout_v1.json"))
        r_h01 = classify_operator_shape("add_relu_fp16_v1", h_ar[0]["values"], custom_splits=meta_ns["PORTFOLIO_META"]["custom_splits"], regime_mode="single")
        r_h02 = classify_operator_shape("add_relu_fp16_v1", h_ar[1]["values"], custom_splits=meta_ns["PORTFOLIO_META"]["custom_splits"], regime_mode="single")
        self.assertEqual(r_h01["regime_id"], "all_shapes")
        self.assertEqual(r_h02["regime_id"], "odd_tail")

        # 3) Locked-slot hallucination does NOT inflate epilogue_slot_attempts (increments slot_locked_rejections instead),
        #    and custom split recomputes parent's best_geo_vs_g0 from filtered p_sids.
        loaded = load_shape_spec("configs/thesis_dev_v2_shapes.json")
        judge_r4: dict = {}

        class _HardeningTransport:
            def __init__(self) -> None:
                self.r = 0

            def invoke(self, *, role, system_prompt, user_payload, schema, receipt_dir, max_tokens=4096):
                receipt_dir.mkdir(parents=True, exist_ok=True)
                req_sha = _write_json(receipt_dir / "request.json", {"role": role})
                if role == "judge":
                    self.r = int(user_payload["round"])
                    if self.r == 4:
                        judge_r4["payload"] = user_payload
                    sp = '{"parent_regime":"all_shapes","child_regime":"small_numel","expr":"NUMEL","op":"<=","threshold":65536}' if self.r == 3 else ""
                    parsed = {
                        "target_regime_id": "all_shapes",
                        "hypothesis": f"r{self.r}",
                        "preferred_action": "slot_patch" if self.r == 2 else "instantiate_skeleton",
                        "target_knobs_json": '{"bm":64,"bn":64,"bk":32,"wm":2,"wn":2,"precision":"f16_mmac","b_layout":"transposed_vec4","pad_a":4,"pad_b":4,"pipeline":"reg_prefetch","group_m":8}',
                        "split_rule_json": sp,
                        "stop_early": False,
                    }
                else:
                    if self.r == 1:
                        parsed = {"action": "instantiate_skeleton", "knobs_json": '{"bm":64,"bn":64,"bk":32,"wm":2,"wn":2,"precision":"f16_mmac","b_layout":"transposed_vec4","pad_a":4,"pad_b":4,"pipeline":"reg_prefetch","group_m":8}', "slot_id": "", "replacement_code": "", "symbol": "", "hip_source": "", "grid_x": "", "grid_y": "", "grid_z": "", "block_x": 64, "rationale": "sk1"}
                    elif self.r == 2:
                        parsed = {"action": "slot_patch", "knobs_json": "{}", "slot_id": "GEMM_EPILOGUE", "replacement_code": "return hlk_f32_to_f16_rn(acc_val);", "symbol": "", "hip_source": "", "grid_x": "", "grid_y": "", "grid_z": "", "block_x": 64, "rationale": "locked epi"}
                    else:
                        parsed = {"action": "instantiate_skeleton", "knobs_json": '{"bm":64,"bn":128,"bk":32,"wm":2,"wn":4,"precision":"f16_mmac","b_layout":"transposed_vec4","pad_a":4,"pad_b":4,"pipeline":"reg_prefetch","group_m":8}', "slot_id": "", "replacement_code": "", "symbol": "", "hip_source": "", "grid_x": "", "grid_y": "", "grid_z": "", "block_x": 64, "rationale": "sk2"}
                resp_sha = _write_json(receipt_dir / "response.json", parsed)
                _write_json(receipt_dir / "request-state.json", {"role": role, "request_sha256": req_sha, "response_sha256": resp_sha, "prompt_tokens": 5, "completion_tokens": 5})
                return LLMCallResult(parsed=parsed, prompt_tokens=5, completion_tokens=5, elapsed_s=0.01, raw_text=json.dumps(parsed))

        class _HardeningEngine:
            def __init__(self) -> None:
                self.n = 0

            def register_portfolio(self, portfolio) -> str:
                return f"reg-{self.n}"

            def evaluate_baseline(self, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("matmul_v1", spec=loaded)
                return "g0-0", {r["shape_id"]: {"g0_median_us": 100.0, "pytorch_median_us": 100.0, "vs_pytorch_speedup": 1.0} for r in shapes}, {}

            def evaluate_candidate(self, *, task_key, regime_id, rows, portfolio, g0_bundle_id, parent_bundle_id, variant, work_dir, collect_pmc):
                self.n += 1
                if self.n == 1:
                    # S01/S02/M01 fast (4.0x), remaining large shapes modest (1.2x)
                    sp = {r["shape_id"]: (4.0 if r["shape_id"] in ("S01", "S02", "M01") else 1.2) for r in rows}
                    return GateOutcome(passed=True, kept=True, statuses={k: "gain" for k in sp}, min_speedups_vs_g0=sp, regime_geomean_vs_g0=2.0, new_bundle_id="b-1")
                # After split moves fast S01/S02 to small_numel, parent (M/L) has ~1.35x vs g0; a 1.15x vs parent (~1.55x vs g0) MUST promote!
                return GateOutcome(passed=True, kept=True, parent_statuses={r["shape_id"]: "gain" for r in rows}, min_speedups_vs_parent={r["shape_id"]: 1.15 for r in rows}, regime_geomean_vs_parent=1.15, new_bundle_id=f"b-{self.n}")

            def evaluate_final(self, *, task_key, g0_bundle_id, portfolio, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                shapes = task_shapes("matmul_v1", spec=loaded)
                return {"g0_bundle_id": g0_bundle_id, "final_bundle_id": "b-f", "final_eval_status": "provisional_pass", "final_metrics": {r["shape_id"]: {"g0_median_us": 50.0, "pytorch_median_us": 100.0, "vs_pytorch_speedup": 2.0} for r in shapes}, "holdout": {}}

        with tempfile.TemporaryDirectory() as td:
            traj = run_skeleton_campaign(
                task_key="matmul_v1",
                arm="full_isa_pmc",
                rounds=4,
                max_repairs=0,
                out_dir=Path(td),
                transport=_HardeningTransport(),
                engine=_HardeningEngine(),
                regime_mode="single",
                allow_custom_splits=True,
                enable_slot_patch=True,
                cooldown_failures=5,
            )
            ld = traj["cost_ledger"]
            self.assertEqual(ld["epilogue_slot_attempts"], 0)
            self.assertEqual(ld["slot_locked_rejections"], 1)
            # Parent regime promoted in R3 after recomputing best_geo_vs_g0 over shrunken p_sids
            self.assertEqual(traj["rounds"][2]["attempts"][0]["regime_geomean_vs_parent"], 1.15)
            self.assertGreaterEqual(ld["gate3_promoted"], 2)


if __name__ == "__main__":
    unittest.main()
