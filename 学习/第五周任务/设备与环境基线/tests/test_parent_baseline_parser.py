"""Unit tests for Task 3 parent baseline parser and metric boundary guards."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


SAMPLE_OBJDUMP_META = """
  .args: []
  .group_segment_fixed_size: 4096
  .kernarg_segment_size: 24
  .max_flat_workgroup_size: 256
  .name: main_kernel
  .private_segment_fixed_size: 0
  .sgpr_count: 24
  .vgpr_count: 48
  .wavefront_size: 64
  v_mmac_f32_16x16x16_f16 v[0:3], v[4:5], v[6:7], v[0:3]
  v_mmac_f32_16x16x16_f16 v[8:11], v[4:5], v[12:13], v[8:11]
"""


class ParentBaselineParserTests(unittest.TestCase):
    def test_parse_elf_metadata_extracts_vgpr_sgpr_lds_spill_and_mmac(self):
        import collect_parent_baselines as mod

        meta = mod.parse_elf_metadata(SAMPLE_OBJDUMP_META)
        self.assertEqual(meta["vgpr"], 48)
        self.assertEqual(meta["sgpr"], 24)
        self.assertEqual(meta["lds_bytes"], 4096)
        self.assertEqual(meta["spill_bytes"], 0)
        self.assertEqual(meta["v_mmac_static_count"], 2)

    def test_failed_pmc_keeps_dynamic_counters_null_and_unknown(self):
        import collect_parent_baselines as mod

        pmc = mod.normalize_pmc_counters({
            "returncode": 1,
            "stderr": "PMC counter unsupported on device",
            "raw_log_path": "/tmp/pmc.log",
        })
        self.assertIsNone(pmc["measured_dram_bytes"])
        self.assertIsNone(pmc["measured_occupancy"])
        self.assertIsNone(pmc["wait_stall_cycles"])
        self.assertEqual(pmc["field_status"]["measured_dram_bytes"], "unknown")
        self.assertEqual(pmc["field_status"]["measured_occupancy"], "unknown")
        self.assertEqual(pmc["field_status"]["wait_stall_cycles"], "unknown")
        self.assertEqual(pmc["raw_log_path"], "/tmp/pmc.log")

    def test_baseline_record_separates_wall_kernel_effective_bw_and_contracts(self):
        import collect_parent_baselines as mod

        rec = mod.build_parent_baseline_record(
            task_key="op02_f32_weekly_v2",
            parent_label="reduce_sum_fp32_b256_t128",
            dtype="float32",
            numeric_profile="F32-v1",
            reference_expr="torch.sum(x, dim=-1, keepdim=True)",
            source_sha256="a" * 64,
            pci_bus_id="0000:86:00.0",
            shape_id="R07",
            dims=[4, 16384],
            normal_wall={"median_us": 11.0, "p90_us": 11.4, "allocation_included": True},
            pytorch_wall={"median_us": 9.9, "p90_us": 10.2, "allocation_included": True},
            hipprof_info={"kernel_us": 4.0, "launch_count": 1, "grid": [4, 1, 1], "block": [128, 1, 1]},
            elf_meta={"vgpr": 20, "sgpr": 16, "lds_bytes": 512, "spill_bytes": 0, "v_mmac_static_count": 0},
            pmc_info=mod.normalize_pmc_counters(None),
            min_bytes=4 * 16384 * 4 + 4 * 4,
        )
        self.assertEqual(rec["contract"]["dtype"], "float32")
        self.assertEqual(rec["contract"]["numeric_profile"], "F32-v1")
        self.assertAlmostEqual(rec["timing"]["pytorch_over_parent_ratio"], 9.9 / 11.0, places=4)
        self.assertEqual(rec["hipprof"]["kernel_us"], 4.0)
        self.assertGreater(rec["derived"]["effective_bandwidth_gbps"], 0.0)
        self.assertIsNone(rec["dynamic_counters"]["measured_dram_bytes"])
        self.assertIsNone(rec["dynamic_counters"]["measured_occupancy"])
        self.assertEqual(rec["dynamic_counters"]["field_status"]["measured_dram_bytes"], "unknown")


if __name__ == "__main__":
    unittest.main()
