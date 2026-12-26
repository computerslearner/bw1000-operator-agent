import json
import tempfile
import unittest
from pathlib import Path

from optimization.hardware_snapshot import (
    SCHEMA_VERSION,
    bind_snapshot,
    load_snapshot,
    normalize_hardware_record,
    snapshot_digest,
    write_snapshot,
)


class HardwareSnapshotTests(unittest.TestCase):
    def record(self):
        return {
            "schema_version": 1,
            "device": {"pci_bus_id": "0000:bf:00.0"},
            "hip_properties": {
                "pci_bus_id": "0000:BF:00.0",
                "name": "BW1000_H",
                "arch": "gfx936:sramecc+:xnack-",
                "wavefront_size": 64,
                "compute_units": 80,
                "max_threads_per_block": 1024,
                "max_threads_per_compute_unit": 2560,
                "shared_memory_per_block_bytes": 65536,
                "shared_memory_per_compute_unit_bytes": 65536,
                "registers_per_block": 196608,
                "device_memory_bytes": 68702699520,
                "device_clock_khz": 1600000,
                "memory_clock_khz": 1800000,
                "memory_bus_width_bits": 4096,
            },
            "hip": "6.3",
            "torch": "2.5.1",
            "tools": {"hipcc": {"stdout": "HIP version"}},
            "measured_occupancy": None,
            "measured_dram_bytes": None,
        }

    def test_normalization_keeps_unknown_dynamic_fields(self):
        snapshot = normalize_hardware_record(self.record())
        self.assertEqual(snapshot["schema_version"], SCHEMA_VERSION)
        self.assertEqual(snapshot["identity"]["arch_family"], "gfx936")
        self.assertEqual(snapshot["identity"]["wavefront_size"], 64)
        self.assertEqual(snapshot["limits"]["lds_bytes_per_block"], 65536)
        self.assertEqual(snapshot["memory"]["theoretical_bandwidth_bytes_per_second"], 1843200000000)
        self.assertEqual(snapshot["memory"]["bandwidth_source"], "static_hipDeviceProp_upper_bound")
        self.assertIsNone(snapshot["kernel_dynamic"]["occupancy"])
        self.assertEqual(snapshot["field_status"]["kernel_dynamic"]["occupancy"], "unknown")

    def test_normalization_preserves_reported_static_and_dynamic_resources(self):
        record = self.record()
        record["kernel_static"] = {
            "threads_per_block": 128,
            "dynamic_lds_bytes": 8192,
            "vgpr_per_thread": 64,
            "mmac_opcode": "v_mmac_f32_16x16x16_f16",
        }
        record["kernel_dynamic"] = {"mmac_instructions": 4096, "occupancy": 0.75}
        snapshot = normalize_hardware_record(record)
        self.assertEqual(snapshot["kernel_static"]["dynamic_lds_bytes"], 8192)
        self.assertEqual(snapshot["field_status"]["kernel_static"]["mmac_opcode"], "static")
        self.assertEqual(snapshot["kernel_dynamic"]["mmac_instructions"], 4096)
        self.assertEqual(snapshot["field_status"]["kernel_dynamic"]["occupancy"], "measured")

    def test_load_binds_source_digest_and_checks_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hardware.json"
            path.write_text(json.dumps(self.record()), encoding="utf-8")
            snapshot = load_snapshot(path, expected_pci="0000:bf:00.0", expected_arch="gfx936")
            self.assertEqual(snapshot["provenance"]["source_path"], str(path.resolve()))
            with self.assertRaises(ValueError):
                load_snapshot(path, expected_pci="0000:00:00.0")

    def test_binding_and_digest_are_deterministic(self):
        snapshot = bind_snapshot(normalize_hardware_record(self.record()), candidate_id="a" * 64, shape_id="L01")
        first = snapshot_digest(snapshot)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            self.assertEqual(write_snapshot(snapshot, path), first)
            self.assertEqual(snapshot_digest(load_snapshot(path)), first)


if __name__ == "__main__":
    unittest.main()
