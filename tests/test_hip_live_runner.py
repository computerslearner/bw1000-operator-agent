"""Unit tests for BW1000 Cards 4-7 hardware guard, xgrammar schemas, and ABI preamble."""
from __future__ import annotations

import unittest

from agent.hip_roles import (
    CODER_SCHEMA,
    DEBUGGER_SCHEMA,
    JUDGE_SCHEMA,
    LAUNCH_SPEC_SCHEMA,
    SINGLE_AGENT_SCHEMA,
    SPLIT_RULE_SCHEMA,
    validate_xgrammar_json_schema,
)
from optimization.hip_live_runner import (
    ALLOWED_COMPUTE_PCIS,
    FORBIDDEN_MODEL_PCIS,
    _extract_timing_metrics,
    build_bound_card_env,
    select_compute_card_from_observations,
    summarize_eval_failure,
    validate_compute_card_selection,
)
from optimization.hip_seed_extractor import build_task_abi_contract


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
        self.assertIn("#define HIP_DIM_M 256", preamble)
        self.assertIn("#define HIP_DIM_N 2048", preamble)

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
