import sys
import unittest
from pathlib import Path

WEEK5_DIR = Path(__file__).resolve().parents[2]
if str(WEEK5_DIR) not in sys.path:
    sys.path.insert(0, str(WEEK5_DIR))

from opt_engine.aa_guard import AAUnsafeError, run_aa_with_stability_gate
from opt_engine.bottleneck_analyzer import (
    analyze_kernel_bottleneck,
    estimate_lds_max_waves_per_cu,
    estimate_vgpr_max_waves_per_cu,
)


class OptEngineCoreTests(unittest.TestCase):
    def test_vgpr_and_lds_occupancy_models_match_gfx936_specs(self):
        # 224 VGPR (MMAC C1 128x256) -> 1 wave/SIMD -> 4 waves/CU (1 block of 256 threads)
        self.assertEqual(estimate_vgpr_max_waves_per_cu(224), 4)
        # 128 VGPR -> 2 waves/SIMD -> 8 waves/CU
        self.assertEqual(estimate_vgpr_max_waves_per_cu(128), 8)
        # 64 VGPR -> 4 waves/SIMD -> 16 waves/CU
        self.assertEqual(estimate_vgpr_max_waves_per_cu(64), 16)
        # 24 VGPR -> 10 waves/SIMD -> 40 waves/CU (2560 threads/CU)
        self.assertEqual(estimate_vgpr_max_waves_per_cu(24), 40)
        # 32 KiB LDS at 256 threads (4 waves/WG) -> 2 blocks/CU -> 8 waves/CU
        self.assertEqual(estimate_lds_max_waves_per_cu(32768, 256), 8)
        # 16 KiB LDS at 256 threads -> 4 blocks/CU -> 16 waves/CU
        self.assertEqual(estimate_lds_max_waves_per_cu(16384, 256), 16)

    def test_analyzer_diagnoses_mmac_c1_vgpr_and_l1_bottlenecks(self):
        # Real numbers from MMAC reformed C1 on 2048^3
        diag = analyze_kernel_bottleneck(
            operator_kind="matmul",
            wall_us=165.57,
            kernel_us=163.0,
            grid_blocks=128,
            workgroup_size=256,
            vgpr_count=224,
            lds_bytes=24576,
            scratch_bytes=0,
            alu_pct=25.61,
            lds_bank_conflict_pct=4.77,
            l1_stall_pct=18.64,
            l2_hit_pct=88.91,
            mmac_call_count=5,
        )
        codes = {b["code"] for b in diag["bottlenecks"]}
        self.assertIn("VGPR_OCCUPANCY_BOUND", codes)
        self.assertIn("L1_STALL_OR_L2_REUSE_BOUND", codes)
        self.assertEqual(diag["theoretical_limits"]["occupancy_limiter"], "vgpr")
        self.assertEqual(diag["theoretical_limits"]["theoretical_max_blocks_per_cu"], 1)
        self.assertIsNone(diag["theoretical_limits"]["measured_occupancy"])
        self.assertTrue(any("use_swizzle" in p for p in diag["prescriptions"]))

    def test_analyzer_diagnoses_reducesum_r07_launch_bound_and_vec_gap(self):
        diag = analyze_kernel_bottleneck(
            operator_kind="reduce_sum",
            wall_us=9.35,
            kernel_us=4.69,
            grid_blocks=4,
            workgroup_size=128,
            vgpr_count=24,
            lds_bytes=512,
            scratch_bytes=0,
            global_vec_loads=0,
            allreduce_count=1,
        )
        self.assertEqual(diag["primary_bottleneck"], "LAUNCH_OR_ALLOC_BOUND")
        codes = {b["code"] for b in diag["bottlenecks"]}
        self.assertIn("COMPILER_VECTORIZATION_GAP", codes)
        self.assertTrue(any("DO NOT add multi-stage" in f for f in diag["forbidden_actions"]))
        self.assertTrue(any("HIP-Direct" in p for p in diag["prescriptions"]))

    def test_aa_guard_retries_transient_noise_and_passes_on_clean_retry(self):
        calls = []

        def fake_measure(attempt: int):
            calls.append(attempt)
            if attempt == 1:
                return {"shapes": {"R07": {"speedup": 2.439, "ref_rel_iqr": 0.35, "cand_rel_iqr": 0.40}}}
            return {"shapes": {"R07": {"speedup": 1.004, "ref_rel_iqr": 0.01, "cand_rel_iqr": 0.01}}}

        sleeps = []
        res = run_aa_with_stability_gate(fake_measure, cooldown_sec=2.0, sleep_fn=sleeps.append)
        self.assertEqual(calls, [1, 2])
        self.assertEqual(sleeps, [2.0])
        self.assertEqual(res["attempts"], 2)
        self.assertAlmostEqual(res["gate_g"], 0.03, places=6)

    def test_aa_guard_aborts_on_persistent_instability(self):
        def always_noisy(attempt: int):
            return {"shapes": {"M2048": {"speedup": 1.15, "ref_rel_iqr": 0.02, "cand_rel_iqr": 0.02}}}

        with self.assertRaises(AAUnsafeError):
            run_aa_with_stability_gate(always_noisy, max_aa_d=0.03, max_attempts=3, cooldown_sec=0.0)


if __name__ == "__main__":
    unittest.main()
