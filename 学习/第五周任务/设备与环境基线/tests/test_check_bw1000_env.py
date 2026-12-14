"""Unit tests for the Week 5 Monday BW1000 device and environment checker."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[4]
for _p in (str(SCRIPT_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _sample_hardware_record(pci: str = "0000:9e:00.0") -> dict:
    return {
        "schema_version": 1,
        "device": {"pci_bus_id": pci, "runtime_index": 7, "name": "BW1000", "arch": "gfx936"},
        "hip_properties": {
            "pci_bus_id": pci,
            "name": "BW1000",
            "arch": "gfx936",
            "wavefront_size": 64,
            "compute_units": 80,
            "max_threads_per_block": 1024,
            "max_threads_per_compute_unit": 2048,
            "max_block_dimensions": [1024, 1024, 1024],
            "max_grid_dimensions": [2147483647, 65535, 65535],
            "shared_memory_per_block_bytes": 65536,
            "shared_memory_per_compute_unit_bytes": 65536,
            "registers_per_block": 65536,
            "device_memory_bytes": 34359738368,
            "device_clock_khz": 1700000,
            "memory_clock_khz": 1600000,
            "memory_bus_width_bits": 4096,
        },
        "torch": "2.5.1+das.opt1.dtk25042",
        "hip": "6.3.25405",
        "python": "3.10.12",
        "tools": {
            "hipcc": {"returncode": 0, "stdout": "dcc version: 25.08.0-0\nclang version 17.0.0", "stderr": ""},
            "hipprof": {"returncode": 0, "stdout": "hipprof 25.04.2", "stderr": ""},
            "tilelang_git": {"returncode": 0, "stdout": "28bb2c7e214323efdebefea7d4772970db48c6c0", "stderr": ""},
            "project_git": {"returncode": 0, "stdout": "f9aed65", "stderr": ""},
        },
        "captured_unix": 1765684800.0,
        "cpu_affinity": [100, 101, 102, 103],
        "load": {"samples": [{"gpu_busy_percent": 0, "mem_busy_percent": 0}]},
        "physical_register_liveness": None,
        "measured_dram_bytes": None,
        "measured_occupancy": None,
    }


def _sample_limits(pci: str = "0000:9e:00.0") -> dict:
    return {
        "pci": pci,
        "run": "bw1000-01",
        "scope": "week3 E20/J20 device limits, scalar FP32, effective copy bytes",
        "fma": {"confirmed": True, "reference": 15.3007, "unit": "TFLOP/s"},
        "copy": {"confirmed": True, "reference": 1326.0017, "unit": "GB/s"},
        "cache_bytes": 8388608,
        "dram_counter_bytes": None,
    }


class CheckBW1000EnvTests(unittest.TestCase):
    def test_matching_pci_produces_canonical_snapshot_and_allows_limits_reuse(self):
        import check_bw1000_env as checker

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hw_path = root / "hardware.json"
            limits_path = root / "limits.json"
            out_dir = root / "out"
            hw_path.write_text(json.dumps(_sample_hardware_record("0000:9e:00.0")), encoding="utf-8")
            limits_path.write_text(json.dumps(_sample_limits("0000:9e:00.0")), encoding="utf-8")

            env_doc = checker.collect_environment(
                out_dir,
                hardware_json=hw_path,
                reference_limits=limits_path,
                repo_root=REPO_ROOT,
                probe_runner=lambda argv: {"status": "ok", "returncode": 0, "stdout": "mock-driver-1.0", "stderr": ""},
            )
            self.assertTrue(env_doc["ceiling_check"]["pci_match"])
            self.assertTrue(env_doc["ceiling_check"]["limits_reuse_allowed"])
            self.assertEqual(env_doc["device"]["pci_bus_id"], "0000:9e:00.0")
            self.assertIn("SKILL.md", env_doc["skills"]["bw1000-operator-optimization"]["files"])
            snapshot = json.loads((out_dir / "hardware_snapshot.json").read_text(encoding="utf-8"))
            self.assertEqual(snapshot["schema_version"], "hcu-hardware-v1")
            self.assertEqual(snapshot["identity"]["pci_bus_id"], "0000:9e:00.0")

    def test_mismatched_pci_blocks_limits_reuse(self):
        import check_bw1000_env as checker

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hw_path = root / "hardware.json"
            limits_path = root / "limits.json"
            out_dir = root / "out"
            hw_path.write_text(json.dumps(_sample_hardware_record("0000:86:00.0")), encoding="utf-8")
            limits_path.write_text(json.dumps(_sample_limits("0000:9e:00.0")), encoding="utf-8")

            env_doc = checker.collect_environment(
                out_dir,
                hardware_json=hw_path,
                reference_limits=limits_path,
                repo_root=REPO_ROOT,
                probe_runner=lambda argv: {"status": "ok", "returncode": 0, "stdout": "mock-driver-1.0", "stderr": ""},
            )
            self.assertFalse(env_doc["ceiling_check"]["pci_match"])
            self.assertTrue(env_doc["ceiling_check"]["pci_mismatch"])
            self.assertFalse(env_doc["ceiling_check"]["limits_reuse_allowed"])

    def test_missing_driver_command_records_unavailable_without_crashing(self):
        import check_bw1000_env as checker

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hw_path = root / "hardware.json"
            out_dir = root / "out"
            hw_path.write_text(json.dumps(_sample_hardware_record()), encoding="utf-8")

            def failing_probe(argv):
                return {"status": "unavailable", "returncode": None, "stdout": "", "stderr": "command not found"}

            env_doc = checker.collect_environment(
                out_dir,
                hardware_json=hw_path,
                repo_root=REPO_ROOT,
                probe_runner=failing_probe,
            )
            self.assertEqual(env_doc["driver"]["status"], "unavailable")
            self.assertIsNone(env_doc["driver"]["value"])

    def test_missing_dynamic_counters_remain_null_and_unknown(self):
        import check_bw1000_env as checker

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hw_path = root / "hardware.json"
            out_dir = root / "out"
            hw_path.write_text(json.dumps(_sample_hardware_record()), encoding="utf-8")

            env_doc = checker.collect_environment(
                out_dir,
                hardware_json=hw_path,
                repo_root=REPO_ROOT,
                probe_runner=lambda argv: {"status": "unavailable", "returncode": None, "stdout": "", "stderr": "n/a"},
            )
            self.assertIsNone(env_doc["dynamic_counters"]["measured_dram_bytes"])
            self.assertIsNone(env_doc["dynamic_counters"]["measured_occupancy"])
            self.assertIsNone(env_doc["dynamic_counters"]["physical_register_liveness"])
            self.assertEqual(env_doc["dynamic_counters"]["field_status"]["measured_dram_bytes"], "unknown")
            self.assertEqual(env_doc["dynamic_counters"]["field_status"]["measured_occupancy"], "unknown")
            self.assertEqual(env_doc["dynamic_counters"]["field_status"]["physical_register_liveness"], "unknown")


if __name__ == "__main__":
    unittest.main()
