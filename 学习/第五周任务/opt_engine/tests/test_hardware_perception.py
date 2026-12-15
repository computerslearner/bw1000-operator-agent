import json
import sys
import unittest
from pathlib import Path

WEEK5_DIR = Path(__file__).resolve().parents[2]
if str(WEEK5_DIR) not in sys.path:
    sys.path.insert(0, str(WEEK5_DIR))

from opt_engine import (
    analyze_gfx936_assembly,
    build_compact_pmc_view,
    diff_parent_vs_candidate,
    estimate_sgpr_max_waves_per_cu,
    get_compact_microarch_card,
)


SAMPLE_MMAC_ASM = """
\tglobal_load_dwordx4 v[0:3], v[4:5], off
\tglobal_load_dwordx4 v[6:9], v[10:11], off
\tds_write_b128 v12, v[0:3]
\ts_waitcnt vmcnt(0) lgkmcnt(0)
\ts_barrier
\tds_read_b64 v[14:15], v16
\tds_read_u16 v17, v18
\tds_read_u16 v19, v20
\tds_read_u16 v21, v22
\tds_read_u16 v23, v24
\tv_mmac_f32_16x16x16_f16 v[30:33], v[14:15], v[17:18], v[30:33]
\tglobal_store_short v[40:41], v30, off
\tglobal_store_short v[42:43], v31, off
\tglobal_store_short v[44:45], v32, off
\tglobal_store_short v[46:47], v33, off
\t.amdhsa_next_free_vgpr 140
\t.amdhsa_next_free_sgpr 48
\t.amdhsa_private_segment_fixed_size 0
\t.amdhsa_group_segment_fixed_size 16384
"""

SAMPLE_REDUCE_ASM = """
\tglobal_load_dwordx4 v[0:3], v[4:5], off
\tds_swizzle_b32 v6, v0 offset:swizzle(QUAD_PERM,1,0,3,2)
\tds_bpermute_b32 v7, v8, v6
\ts_waitcnt vmcnt(0)
\t.vgpr_count: 24
\t.sgpr_count: 16
\t.private_segment_fixed_size: 0
\t.group_segment_fixed_size: 32
"""

SAMPLE_BASE_PMC = """
kernel-name:"_ZN2at6native12_GLOBAL__N_143distribution_elementwise_grid_stride_kernel"
 kernel dispatch index                     0
 process id                                12345
 grid size                                 204800
 work group size                           256
 shared memory size                        0
 scratch size                              0
 vgpr count                                48
 sgpr count                                32
 kernel time                               0.000050(s)

kernel-name:"gemm_serial_sw_kernel"
 kernel dispatch index                     4
 gpu id                                    4
 process id                                12345
 thread id                                 12345
 signal handle                             0x0
 grid size                                 32768
 work group size                           256
 shared memory size                        24576
 scratch size                              0
 vgpr count                                224
 sgpr count                                32
 kernel time                               0.000176(s)
 processed ALU instructions                25.6113683352(%)
 performance                               2643.668585(Gflops)
 shared memory operation                   2424832
 shared memory bank conflict               4.7709734719(%)
 L1 cache unit is active                   55.0(%)
 L1 cache unit is stalled                  18.64(%)
 L2 cache hit rate                         88.91(%)
"""

SAMPLE_READ_PMC = """
kernel-name:"gemm_serial_sw_kernel"
 number of L2 cache read requests          524288.0000000000
 size of L2 cache read                     131072.0000000000(kilobytes)
"""

SAMPLE_WRITE_PMC = """
kernel-name:"gemm_serial_sw_kernel"
 number of L2 cache write requests         131072.0000000000
 size of L2 cache write                    8192.0000000000(kilobytes)
"""


class HardwarePerceptionTests(unittest.TestCase):
    def test_compact_microarch_card_is_small_and_declares_no_agpr(self):
        card = get_compact_microarch_card()
        blob = json.dumps(card)
        self.assertLess(len(blob), 800)
        self.assertEqual(card["cu_and_wave"]["compute_units"], 80)
        self.assertEqual(card["cu_and_wave"]["wavefront_size"], 64)
        self.assertFalse(card["registers"]["agpr_supported"])
        self.assertEqual(estimate_sgpr_max_waves_per_cu(32), 40)
        self.assertLess(estimate_sgpr_max_waves_per_cu(96), 40)

    def test_isa_analyzer_detects_mmac_scalar_lds_reads_and_c_stores(self):
        isa = analyze_gfx936_assembly(SAMPLE_MMAC_ASM, operator_kind="matmul")
        self.assertEqual(isa["registers"]["vgpr"], 140)
        self.assertEqual(isa["registers"]["sgpr"], 48)
        self.assertEqual(isa["registers"]["agpr"], 0)
        self.assertEqual(isa["v_mmac_count"], 1)
        self.assertEqual(isa["global_load"]["vec4_128b"], 2)
        self.assertEqual(isa["lds_read"]["narrow_16b"], 4)
        self.assertEqual(isa["lds_read"]["wide_64_128b"], 1)
        flags = " ".join(isa["isa_flags"])
        self.assertIn("NARROW_16B_LDS_READS", flags)
        self.assertIn("SCALAR_16B_C_STORE", flags)
        self.assertIn("HIGH_VGPR_CAPS_RESIDENCY", flags)

    def test_isa_analyzer_detects_reduce_vec4_and_wave_shuffle(self):
        isa = analyze_gfx936_assembly(SAMPLE_REDUCE_ASM, operator_kind="reduce_sum")
        self.assertEqual(isa["registers"]["vgpr"], 24)
        self.assertEqual(isa["global_load"]["wide_ratio"], 1.0)
        self.assertEqual(isa["wave_shfl_count"], 2)
        self.assertEqual(isa["isa_flags"], [])

    def test_triple_pmc_view_drops_noise_and_computes_l2_amplification(self):
        # 2048^3 FP16 A+B = 16 MiB logical input, C = 8 MiB logical output
        view = build_compact_pmc_view(
            base_pmc_text=SAMPLE_BASE_PMC,
            read_pmc_text=SAMPLE_READ_PMC,
            write_pmc_text=SAMPLE_WRITE_PMC,
            logical_input_bytes=16 * 1024 * 1024,
            logical_output_bytes=8 * 1024 * 1024,
        )
        self.assertEqual(len(view["kernels"]), 1)
        k = view["kernels"][0]
        self.assertEqual(k["kernel_name"], "gemm_serial_sw_kernel")
        self.assertNotIn("process id", k)
        self.assertNotIn("signal handle", k)
        self.assertEqual(k["agpr"], 0)
        self.assertAlmostEqual(k["l2_read_amplification"], 8.0, places=3)
        self.assertAlmostEqual(k["l2_write_amplification"], 1.0, places=3)
        self.assertIsNone(view["dynamic_unknown"]["measured_occupancy"])

    def test_diff_parent_vs_candidate_is_compact_and_high_signal(self):
        parent_m = {
            "wall_us": 190.1, "kernel_us": 185.0, "grid_blocks": 256, "workgroup_size": 256,
            "vgpr": 136, "sgpr": 32, "lds_bytes": 16384, "scratch_bytes": 0,
            "lds_bank_conflict_pct": 8.57, "l1_stall_pct": 14.52, "l2_hit_pct": 90.74,
            "l2_read_amplification": 16.0,
        }
        cand_m = {
            "wall_us": 165.6, "kernel_us": 163.0, "grid_blocks": 128, "workgroup_size": 256,
            "vgpr": 224, "sgpr": 32, "lds_bytes": 24576, "scratch_bytes": 0,
            "lds_bank_conflict_pct": 4.77, "l1_stall_pct": 18.64, "l2_hit_pct": 88.91,
            "l2_read_amplification": 8.0,
        }
        cand_isa = analyze_gfx936_assembly(SAMPLE_MMAC_ASM, operator_kind="matmul")
        cand_isa["status"] = "ok"
        diff = diff_parent_vs_candidate(
            operator_kind="matmul",
            parent_metrics=parent_m,
            cand_metrics=cand_m,
            cand_isa=cand_isa,
        )
        blob = json.dumps(diff)
        self.assertLess(len(blob), 1400)
        self.assertIn("vgpr", diff["residency_delta"])
        self.assertIn("l2_read_amplification", diff["pmc_delta"])
        self.assertIn("lds_read_wide_ratio", diff["isa_delta"])
        self.assertLessEqual(len(diff["next_action_hints"]), 2)
        self.assertLessEqual(len(diff["forbidden_actions"]), 2)


if __name__ == "__main__":
    unittest.main()
