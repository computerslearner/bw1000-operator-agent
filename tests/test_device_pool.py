import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from runner import device
from runner.device_pool import choose, scan, binding_environment


class DevicePoolTests(unittest.TestCase):
    def snapshots(self):
        return [{"runtime_index": i, "pci_bus_id": f"0000:{i:02x}:00.0",
                 "samples": [{"gpu_busy_percent": 0, "mem_busy_percent": 100,
                              "vram_used_bytes": 0 if i == 6 else 60*2**30,
                              "vram_total_bytes": 64*2**30} for _ in range(3)]}
                for i in range(8)]

    def test_selects_low_load_and_free_memory_instead_of_fixed_index(self):
        record = choose(self.snapshots(), min_free_bytes=8*2**30, max_busy=10)
        self.assertEqual(record["runtime_index"], 6)

    def test_rejects_transient_load_and_missing_readings(self):
        rows = self.snapshots()
        rows[6]["samples"][1]["gpu_busy_percent"] = 90
        with self.assertRaises(RuntimeError):
            choose(rows, min_free_bytes=8*2**30, max_busy=10)
        rows[6]["samples"][1]["gpu_busy_percent"] = None
        with self.assertRaises(RuntimeError):
            choose(rows, min_free_bytes=8*2**30, max_busy=10)

    def test_requires_eight_unique_pci_identities(self):
        for rows in [self.snapshots()[:7], self.snapshots()+[self.snapshots()[0]]]:
            with self.assertRaises(ValueError):
                choose(rows, min_free_bytes=8*2**30, max_busy=10)

    def test_selection_environment_is_child_local_and_replaces_all_masks(self):
        with patch.object(os, "environ", {"ROCR_VISIBLE_DEVICES":"0", "CUDA_VISIBLE_DEVICES":"1"}):
            env = binding_environment({"runtime_index":6,"pci_bus_id":"0000:06:00.0"})
        self.assertEqual(env["HIP_VISIBLE_DEVICES"], "6")
        self.assertNotIn("ROCR_VISIBLE_DEVICES", env)
        self.assertEqual(env["HLK_DEVICE_PCI"], "0000:06:00.0")

    def test_override_requires_a_matching_mapping_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"env").mkdir()
            (root/"env/device_mapping.json").write_text(json.dumps({
                "assigned_runtime_index":5,"assigned_pci_bus_id":"0000:b8:00.0",
                "devices":[{"runtime_index":6,"pci_bus_id":"0000:bf:00.0"}]}))
            with patch.object(device,"ROOT",root), patch.object(os,"environ",{
                    "HLK_DEVICE_PCI":"0000:bf:00.0","HLK_DEVICE_INDEX":"6"}):
                self.assertEqual(device.assigned_pci_bus_id(),"0000:bf:00.0")
                os.environ["HLK_DEVICE_INDEX"]="5"
                with self.assertRaises(ValueError):
                    device.assigned_pci_bus_id()

    def test_sysfs_collection_preserves_unavailable_and_mem_busy(self):
        with tempfile.TemporaryDirectory() as tmp:
            # scan() only uses this fixture name as a sysfs directory component.
            # A real PCI address contains colons, which Windows cannot create.
            path=Path(tmp)/"fake-pci-6"
            path.mkdir()
            (path/"gpu_busy_percent").write_text("0")
            (path/"mem_busy_percent").write_text("100")
            rows=scan([{"runtime_index":6,"pci_bus_id":path.name}],samples=2,interval=0,sysfs=Path(tmp))
            self.assertEqual(rows[0]["samples"][0]["mem_busy_percent"],100)
            self.assertIsNone(rows[0]["samples"][0]["vram_total_bytes"])


if __name__ == "__main__":
    unittest.main()
