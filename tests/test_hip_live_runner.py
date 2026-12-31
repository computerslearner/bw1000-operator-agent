"""Unit tests for BW1000 Cards 4-7 hardware guard, xgrammar schemas, and ABI preamble."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from optimization import hip_compiler
from agent.hip_campaign import SimulatedEvaluatorBackend, run_hip_multishape_campaign
from agent.hip_roles import (
    CODER_PATCH_SCHEMA,
    CODER_SCHEMA,
    DEBUGGER_SCHEMA,
    JUDGE_SCHEMA,
    LAUNCH_SPEC_SCHEMA,
    SINGLE_AGENT_SCHEMA,
    SPLIT_RULE_SCHEMA,
    ScriptedModelDispatcher,
    build_coder_payload,
    build_judge_payload,
    build_single_agent_payload,
    validate_xgrammar_json_schema,
)
from analysis.hip_multishape_audit import render_ablation_markdown, summarize_ablation_suite
from optimization.hip_live_runner import (
    ALLOWED_COMPUTE_PCIS,
    FORBIDDEN_MODEL_PCIS,
    _extract_timing_metrics,
    build_bound_card_env,
    select_compute_card_from_observations,
    summarize_eval_failure,
    validate_compute_card_selection,
)
from optimization.hip_multishape import HIPLaunchSpec, HIPRegimeVariant
from optimization.hip_seed_extractor import build_task_abi_contract
from optimization.hip_verifier import preflight_hip_variant


def _mock_eight_card_rows(*, busy_map: dict[int, int] | None = None) -> list[dict]:
    busy = busy_map or {}
    pcis = [
        "0000:05:00.0",
        "0000:2b:00.0",
        "0000:14:00.0",
        "0000:1c:00.0",
        "0000:86:00.0",
        "0000:b8:00.0",
        "0000:bf:00.0",
        "0000:9e:00.0",
    ]
    total = 64 * (2**30)
    rows = []
    for idx, pci in enumerate(pcis):
        used = (60 * (2**30)) if idx < 4 else (20 * (2**20))
        rows.append({
            "runtime_index": idx,
            "pci_bus_id": pci,
            "samples": [
                {
                    "unix_time": 1700000000.0 + s,
                    "gpu_busy_percent": busy.get(idx, 0),
                    "mem_busy_percent": 0,
                    "vram_used_bytes": used,
                    "vram_total_bytes": total,
                }
                for s in range(3)
            ],
        })
    return rows


class TestHIPLiveRunnerAndSchemas(unittest.TestCase):
    def test_agent_requires_native_launch_when_requested(self):
        graph = object()
        with patch.object(hip_compiler.os, "environ", {"HLK_FORBID_CTYPE_FALLBACK": "1"}):
            with patch.object(hip_compiler, "prepare_launch", side_effect=ImportError("launcher missing")):
                with self.assertRaisesRegex(RuntimeError, "fallback is forbidden"):
                    hip_compiler.prepare_hip_launch(graph)
            with patch.object(hip_compiler, "prepare_launch", return_value=graph):
                with self.assertRaisesRegex(RuntimeError, "uses ctypes"):
                    hip_compiler.prepare_hip_launch(graph)
            native = object()
            with patch.object(hip_compiler, "prepare_launch", return_value=native):
                self.assertIs(hip_compiler.prepare_hip_launch(graph), native)
        with patch.object(hip_compiler.os, "environ", {}), patch.object(hip_compiler, "prepare_launch", side_effect=ImportError):
            self.assertIs(hip_compiler.prepare_hip_launch(graph), graph)

    def test_legacy_agent_contracts_match_controller(self):
        task = "rmsnorm_v1"
        abi = build_task_abi_contract(task)
        args = dict(task_key=task, abi=abi, scoreboard={}, isa_report=None, pmc_diff=None,
                    history=[], round_index=1, max_rounds=1, locked_target_regime="wide_aligned",
                    measurement_policy={"observed_fields": ["complete_call_timing"]})
        judge = build_judge_payload(arm="full_isa_pmc", **args)
        single = build_single_agent_payload(current_hip_by_regime={}, **args)
        self.assertEqual(single["controller_lock"], judge["controller_lock"])
        self.assertEqual(single["controller_lock"]["target_regime_id"], args["locked_target_regime"])
        self.assertEqual(single["measurement_policy"], args["measurement_policy"])
        self.assertEqual(validate_xgrammar_json_schema(CODER_PATCH_SCHEMA), [])
        coder = build_coder_payload(task_key=task, abi=abi, regime_id="wide_aligned",
                                    regime_shapes=[], current_hip_source="parent", prescription={},
                                    current_source_sha256="a" * 64, target_shape_ids=["M01"], patch_first=True)
        self.assertEqual(coder["response_mode"], "unified_diff_lines")
        self.assertEqual(coder["current_source_sha256"], "a" * 64)
        self.assertEqual(coder["target_shape_ids"], ["M01"])

    def test_cards_0_to_3_and_model_pcis_strictly_forbidden(self) -> None:
        for idx in (0, 1, 2, 3):
            with self.assertRaises(PermissionError):
                validate_compute_card_selection(idx)
        for pci in FORBIDDEN_MODEL_PCIS:
            with self.assertRaises(PermissionError):
                validate_compute_card_selection(6, pci)
        with self.assertRaises(PermissionError):
            validate_compute_card_selection(4, "0000:bf:00.0")  # mismatch index vs PCI

        for pci, idx in ALLOWED_COMPUTE_PCIS.items():
            validate_compute_card_selection(idx, pci)

    def test_select_compute_card_prefers_card6_and_never_picks_0_to_3(self) -> None:
        rows = _mock_eight_card_rows()
        chosen = select_compute_card_from_observations(rows, preferred_card=6, min_free_gib=40, max_busy=10)
        self.assertEqual(chosen["runtime_index"], 6)
        self.assertEqual(chosen["pci_bus_id"], "0000:bf:00.0")

        env = build_bound_card_env(chosen, base_env={"HIP_VISIBLE_DEVICES": "0", "HLK_PREPARED_LAUNCH_BINDING": "{}"})
        self.assertEqual(env["HIP_VISIBLE_DEVICES"], "6")
        self.assertEqual(env["HLK_DEVICE_INDEX"], "6")
        self.assertEqual(env["HLK_DEVICE_PCI"], "0000:bf:00.0")
        self.assertNotIn("HLK_PREPARED_LAUNCH_BINDING", env)

        # If Card 6 is busy, fall back strictly within {4, 5, 7}
        rows_busy6 = _mock_eight_card_rows(busy_map={6: 85})
        chosen_fb = select_compute_card_from_observations(rows_busy6, preferred_card=6, min_free_gib=40, max_busy=10)
        self.assertIn(chosen_fb["runtime_index"], {4, 5, 7})

        # Even if Cards 0-3 appear idle and Cards 4-7 are all busy, NEVER pick Cards 0-3
        rows_all_4_7_busy = _mock_eight_card_rows(busy_map={4: 95, 5: 95, 6: 95, 7: 95})
        for r in rows_all_4_7_busy[:4]:
            for s in r["samples"]:
                s["vram_used_bytes"] = 0
                s["gpu_busy_percent"] = 0
        with self.assertRaises(RuntimeError):
            select_compute_card_from_observations(rows_all_4_7_busy, preferred_card=6, min_free_gib=40, max_busy=10)

        # Explicitly asking for Card 0-3 raises PermissionError immediately
        for bad in (0, 1, 2, 3):
            with self.assertRaises(PermissionError):
                select_compute_card_from_observations(rows, preferred_card=bad)

    def test_all_role_schemas_pass_xgrammar_validation(self) -> None:
        for name, schema in (
            ("LAUNCH_SPEC_SCHEMA", LAUNCH_SPEC_SCHEMA),
            ("SPLIT_RULE_SCHEMA", SPLIT_RULE_SCHEMA),
            ("JUDGE_SCHEMA", JUDGE_SCHEMA),
            ("CODER_SCHEMA", CODER_SCHEMA),
            ("DEBUGGER_SCHEMA", DEBUGGER_SCHEMA),
            ("SINGLE_AGENT_SCHEMA", SINGLE_AGENT_SCHEMA),
        ):
            errs = validate_xgrammar_json_schema(schema)
            self.assertEqual(errs, [], f"{name} failed xgrammar validation: {errs}")

    def test_summarize_eval_failure_compacts_large_reports(self) -> None:
        raw = {
            "status": "numeric_fail",
            "stage": "correctness",
            "correctness": {
                "cases": [
                    {"case_id": "M01-uniform", "shape_id": "M01", "status": "provisional_pass"},
                    {
                        "case_id": "M04-uniform",
                        "shape_id": "M04",
                        "pattern": "uniform",
                        "status": "numeric_fail",
                        "reason": "value_mismatch",
                        "max_abs_error": 0.125,
                        "bad_element_count": 17,
                        "worst_position": [0, 1002],
                        "first_violation": {"index": 1002, "reference": 1.0, "candidate": 0.875},
                    },
                ]
            },
        }
        summary = summarize_eval_failure(raw)
        self.assertEqual(summary["status"], "numeric_fail")
        self.assertEqual(summary["failed_case_count"], 1)
        self.assertEqual(summary["failed_cases"][0]["shape_id"], "M04")
        self.assertEqual(summary["failed_cases"][0]["first_violation"]["index"], 1002)

    def test_abi_preamble_has_no_pragma_once_and_includes_guarded_helpers(self) -> None:
        abi = build_task_abi_contract("reduce_sum_v1")
        preamble = abi.render_abi_preamble([256, 2048], "reduce_sum_hip")
        self.assertNotIn("#pragma once", preamble)
        self.assertIn("#ifndef HLK_HIP_SHAPE_ABI_H", preamble)
        self.assertIn("hlk_wave64_sum_f32", preamble)
        self.assertIn("hlk_block_sum_f32", preamble)
        self.assertIn("hlk_mmac_f32_16x16x16_f16", preamble)
        self.assertIn("hlk_dual_round_bias_silu_f16", preamble)
        self.assertIn("#define HIP_DIM_M 256", preamble)
        self.assertIn("#define HIP_DIM_N 2048", preamble)

    def test_launch_spec_accepts_hip_dim_aliases(self) -> None:
        spec = HIPLaunchSpec(
            symbol="ln_wide_hip",
            block=(256, 1, 1),
            grid_expr=("HIP_DIM_M", "ceildiv(HIP_DIM_N, 2048)", "1"),
            shared_bytes_expr="0",
        )
        res = spec.resolve_for_dims(("M", "N"), (512, 4096), 4)
        self.assertEqual(res["grid"], [512, 2, 1])
        self.assertEqual(res["block"], [256, 1, 1])

    def test_verifier_catches_predefined_hlk_helper_redefinition(self) -> None:
        abi = build_task_abi_contract("reduce_sum_v1")
        bad_src = (
            '__device__ __forceinline__ float hlk_f16_to_f32(__half h) { return __half2float(h); }\n'
            'extern "C" __global__ void rs_hip(const __half* __restrict__ x, float* __restrict__ output) {\n'
            '  int r = blockIdx.x; if (r < HIP_DIM_M) output[r] = hlk_f16_to_f32(x[r * HIP_DIM_N]);\n'
            '}\n'
        )
        variant = HIPRegimeVariant(
            regime_id="wide_aligned",
            hip_source=bad_src,
            launch_spec=HIPLaunchSpec("rs_hip", (64, 1, 1), ("HIP_DIM_M", "1", "1"), "0"),
            primitive_id="vec128_uint4_main_scalar_tail",
        )
        rep = preflight_hip_variant(
            abi,
            variant,
            [{"shape_id": "M02", "values": [256, 2048]}, {"shape_id": "L01", "values": [512, 4096]}],
        )
        self.assertFalse(rep.passed)
        self.assertIn("PREDEFINED_HELPER_REDEFINED", {e["code"] for e in rep.errors})

    def test_ablation_suite_summary_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            suite_dir = Path(tmp)
            for arm in ("full_isa_pmc", "blind_hip"):
                disp = ScriptedModelDispatcher({"judge": [{"action": "stop", "target_regime_id": "wide_aligned", "bottleneck_class": "mem", "primitive_id": "none", "hypothesis": "h", "falsification": "f"}]})
                run_hip_multishape_campaign(
                    task_key="reduce_sum_v1",
                    out_dir=suite_dir / arm,
                    dispatcher=disp,
                    evaluator=SimulatedEvaluatorBackend(),
                    arm=arm,
                    max_rounds=1,
                )
            summary = summarize_ablation_suite(suite_dir, arms=("full_isa_pmc", "blind_hip"))
            self.assertTrue(summary["all_audits_passed"])
            self.assertEqual(len(summary["arms"]), 2)
            md = render_ablation_markdown(summary)
            self.assertIn("`full_isa_pmc`", md)
            self.assertIn("`blind_hip`", md)

    def test_campaign_records_model_output_truncation_without_crashing(self) -> None:
        class _TruncatingDispatcher:
            def invoke(self, role, system_prompt, payload, schema, directory, timeout_seconds):
                raise ValueError("truncated or incomplete model response")

        with tempfile.TemporaryDirectory() as tmp:
            traj = run_hip_multishape_campaign(
                task_key="reduce_sum_v1",
                out_dir=Path(tmp) / "trunc",
                dispatcher=_TruncatingDispatcher(),
                evaluator=SimulatedEvaluatorBackend(),
                arm="blind_hip",
                max_rounds=2,
            )
            self.assertEqual(len(traj["history"]), 2)
            self.assertEqual(traj["history"][0]["gate_outcome"], "model_output_truncated")
            self.assertEqual(traj["cost_ledger"]["total_requests"], 2)

    def test_extract_timing_metrics_reads_weekly_wall_schema(self) -> None:
        report = {
            "timing": {
                "shapes": [
                    {
                        "shape_id": "M02",
                        "wall_speedup": 1.425,
                        "candidate": {"wall_group_mean_us": {"median_us": 18.25}},
                        "reference": {"wall_group_mean_us": {"median_us": 26.01}},
                    }
                ]
            }
        }
        metrics = _extract_timing_metrics(report)
        self.assertEqual(metrics["M02"]["g0_median_us"], 18.25)
        self.assertEqual(metrics["M02"]["pytorch_median_us"], 26.01)
        self.assertEqual(metrics["M02"]["vs_pytorch_speedup"], 1.425)
        self.assertEqual(metrics["M02"]["vs_g0_speedup"], 1.0)


if __name__ == "__main__":
    unittest.main()
