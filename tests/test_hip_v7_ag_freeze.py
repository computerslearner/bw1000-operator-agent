"""Unit tests for the independent HIP-Forge v7 formal freeze branch (feature/hip-v7-ag-freeze)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent.hip_skeleton_agent import compute_adaptive_rounds
from optimization.shape_registry import (
    HIP_V7_FORMAL_HOLDOUT_SPEC_VERSION,
    load_shape_spec,
    shape_set_digest,
)
from runner.task_registry import get_task_adapter
from scripts.run_hip_v7_ag_freeze import build_protocol_record, scan_secrets


ROOT = Path(__file__).resolve().parents[1]


class TestHipV7AgFreeze(unittest.TestCase):
    def test_formal_holdout_registered_for_all_10_tasks(self) -> None:
        spec_path = ROOT / "configs" / "hip_v7_formal_holdout_v1.json"
        spec = load_shape_spec(spec_path)
        self.assertEqual(spec["spec_version"], HIP_V7_FORMAL_HOLDOUT_SPEC_VERSION)
        self.assertEqual(len(spec["tasks"]), 10)
        digest = shape_set_digest(spec)
        self.assertEqual(len(digest), 64)
        for row in spec["tasks"]:
            adapter = get_task_adapter(row["task_key"])
            h = adapter.contract_hash("configs/hip_v7_formal_holdout_v1.json")
            self.assertEqual(len(h), 64)

    def test_authentic_v7_adaptive_rounds_not_capped_at_8(self) -> None:
        self.assertEqual(compute_adaptive_rounds(3), 6)
        self.assertEqual(compute_adaptive_rounds(4), 8)
        self.assertEqual(compute_adaptive_rounds(5), 9)
        self.assertEqual(compute_adaptive_rounds(6), 10)

    def test_freeze_config_uses_numa_node1_and_forbids_ctype_fallback(self) -> None:
        cfg = json.loads((ROOT / "configs" / "hip_v7_ag_freeze_v1.json").read_text(encoding="utf-8"))
        self.assertFalse(cfg["formal_performance_eligible"])
        self.assertEqual(cfg["hardware"]["card_numa_node"], 1)
        self.assertTrue(cfg["hardware"]["require_native_hip_launch"])
        self.assertTrue(cfg["hardware"]["forbid_ctype_fallback"])
        for card_str, cpu in cfg["hardware"]["numa_local_cpu_affinity"].items():
            self.assertIn(int(card_str), (4, 5, 6, 7))
            self.assertTrue(96 <= int(cpu) <= 191, f"Card {card_str} CPU {cpu} not on NUMA Node 1")

    def test_protocol_record_and_secret_scan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            rec = build_protocol_record(ROOT / "configs" / "hip_v7_ag_freeze_v1.json", out_dir)
            self.assertFalse(rec["formal_performance_eligible"])
            self.assertEqual(rec["adaptive_rounds_table"], {"3": 6, "4": 8, "5": 9, "6": 10})
            self.assertEqual(len(rec["task_contract_hashes"]), 10)
            self.assertTrue((out_dir / "protocol_record.json").is_file())
            self.assertEqual(scan_secrets(out_dir), [])
            # False-positive guard: skeleton prefix sk_ must not trigger
            (out_dir / "ok.json").write_text('{"tag":"sk_wide_aligned_r1"}', encoding="utf-8")
            self.assertEqual(scan_secrets(out_dir), [])
            # Real secret must trigger
            (out_dir / "bad.log").write_text("token=sk-1234567890abcdefghij12345", encoding="utf-8")
            self.assertEqual(len(scan_secrets(out_dir)), 1)

    def test_forbid_ctype_fallback_raises_when_prepare_launch_fails(self) -> None:
        from optimization import hip_compiler
        from optimization.hip_gfx936_library import make_add_relu_hip
        from optimization.hip_seed_extractor import build_task_abi_contract

        abi = build_task_abi_contract("add_relu_fp16_v1")
        kern = make_add_relu_hip(vec_width=8, block_threads=256, items_per_thread=1)

        class _FakeCompiler:
            def compile_code_object(self, *args, **kwargs):
                return hip_compiler.CompiledHIPArtifact(elf_bytes=b"\x7fELFfake")

        with mock.patch("runner.device_package.LaunchGraph", return_value=object()), \
             mock.patch("optimization.hip_compiler.checked_graph", return_value=None), \
             mock.patch("runner.device_package.prepare_launch", side_effect=RuntimeError("no _hip_launch")), \
             mock.patch.dict(os.environ, {"HLK_FORBID_CTYPE_FALLBACK": "1"}):
            with self.assertRaises(RuntimeError):
                hip_compiler.build_live_hip_callable(
                    abi=abi, dims=[256], hip_source=kern.hip_source, launch_spec=kern.launch_spec, compiler=_FakeCompiler()
                )


if __name__ == "__main__":
    unittest.main()
