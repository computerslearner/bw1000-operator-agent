"""Tests for gfx936 ISA analyzer, hipprof triple-PMC diff, and multi-shape HCU_DEVICE_PACKAGE compiler."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from optimization.hip_compiler import MockHipccBackend, export_portfolio_device_package
from optimization.hip_isa_pmc import (
    analyze_gfx936_assembly,
    build_parent_candidate_diff,
    estimate_gfx936_waves_per_cu,
    parse_hipprof_triple_pmc,
)
from optimization.hip_multishape import HIPLaunchSpec, HIPRegimeVariant
from optimization.hip_seed_extractor import initialize_portfolio_from_frozen_g0
from optimization.shape_registry import task_shapes
from runner.device_package import checked_graph


class TestHipIsaPmcAndCompiler(unittest.TestCase):
    def test_gfx936_vgpr_occupancy_and_spill_analysis(self):
        occ72 = estimate_gfx936_waves_per_cu(72, 48, 256, 16384)
        self.assertEqual(occ72["estimated_max_waves_per_cu"], 12)
        self.assertEqual(occ72["occupancy_limiter"], "vgpr_limited")

        asm_spill = """
.amdhsa_next_free_vgpr 160
.amdhsa_next_free_sgpr 64
.amdhsa_private_segment_fixed_size 128
.amdhsa_group_segment_fixed_size 24576
global_load_dwordx4 v[0:3], v[4:5], off
global_load_ushort v6, v[4:5], off
ds_read_b128 v[8:11], v12
v_mmac_f32_16x16x16_f16 v[16:19], v[0:1], v[2:3], v[16:19]
s_waitcnt vmcnt(0)
s_barrier
"""
        isa = analyze_gfx936_assembly(asm_spill, block_threads=256, is_matmul=True)
        self.assertEqual(isa["vgpr_count"], 160)
        self.assertEqual(isa["agpr_count"], 0)
        self.assertEqual(isa["scratch_spill_bytes"], 128)
        self.assertEqual(isa["estimated_max_waves_per_cu"], 4)
        self.assertEqual(isa["v_mmac_count"], 1)
        self.assertAlmostEqual(isa["global_load_dwordx4_ratio"], 0.5)
        self.assertIn("SCRATCH_SPILL_DETECTED", isa["isa_flags"])
        self.assertIn("VGPR_OCCUPANCY_CLIFF_4W", isa["isa_flags"])

    def test_parse_hipprof_triple_pmc_filters_noise_and_builds_diff(self):
        pmc_base = """
kernel-name: "at::native::distribution_elementwise_grid_stride_kernel_Philox"
  kernel time                0.000010
  grid size                  1024
  work group size            256
kernel-name: "mbs_tall_gfx936"
  kernel time                0.000420
  grid size                  32768
  work group size            256
  L1 cache unit is active    68.5
  L1 cache unit is stalled   12.2
  L2 cache hit rate          81.4
"""
        pmc_read = """
kernel-name: "mbs_tall_gfx936"
  size of L2 cache read              2048.0
  number of L2 cache read requests   32768
"""
        pmc_write = """
kernel-name: "mbs_tall_gfx936"
  size of L2 cache write             512.0
  number of L2 cache write requests  8192
"""
        parsed = parse_hipprof_triple_pmc(
            pmc_base, pmc_read, pmc_write, logical_read_bytes=1024 * 1024, logical_write_bytes=512 * 1024
        )
        self.assertEqual(len(parsed["kernels"]), 1)
        k = parsed["kernels"][0]
        self.assertEqual(k["kernel_name"], "mbs_tall_gfx936")
        self.assertAlmostEqual(k["kernel_time_us"], 420.0)
        self.assertEqual(k["grid_blocks"], 128)
        self.assertAlmostEqual(k["l2_read_amplification"], 2.0)
        self.assertAlmostEqual(k["l2_write_amplification"], 1.0)
        self.assertIsNone(parsed["dynamic_unknown"]["measured_occupancy"])

        diff = build_parent_candidate_diff(
            {"vgpr_count": 128, "sgpr_count": 48, "scratch_spill_bytes": 64, "estimated_max_waves_per_cu": 8, "global_load_dwordx4_ratio": 0.2, "v_mmac_count": 4, "s_barrier_count": 4},
            {"vgpr_count": 64, "sgpr_count": 48, "scratch_spill_bytes": 0, "estimated_max_waves_per_cu": 16, "global_load_dwordx4_ratio": 0.9, "v_mmac_count": 8, "s_barrier_count": 2, "isa_flags": []},
            {"kernels": [{"kernel_time_us": 550.0, "l1_stall_pct": 25.0, "l2_hit_pct": 70.0, "l2_read_amplification": 3.0, "l2_write_amplification": 1.0}]},
            parsed,
            paired_speedups={"L04": 1.31},
        )
        self.assertEqual(diff["isa_diff"]["vgpr_delta"], -64)
        self.assertEqual(diff["isa_diff"]["spill_bytes_delta"], -64)
        self.assertEqual(diff["isa_diff"]["waves_per_cu_delta"], 8)
        self.assertAlmostEqual(diff["pmc_diff"]["kernel_time_us_delta"], -130.0)

    def test_export_portfolio_device_package_preserves_untouched_g0_and_passes_checked_graph(self):
        from agent.hip_campaign import _default_cases_from_shapes, _default_g0_graphs

        portfolio = initialize_portfolio_from_frozen_g0("matmul_bias_silu_v1")
        shapes = task_shapes("matmul_bias_silu_v1")
        cases = _default_cases_from_shapes(portfolio.abi, shapes)
        g0_graphs = _default_g0_graphs(cases, portfolio.g0_candidate_id)

        hip_src = """#include "hip_shape_abi.h"
extern "C" __global__ void mbs_tall_v1(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    const __half* __restrict__ bias,
    __half* __restrict__ output) {
    int i = blockIdx.y * 128 + threadIdx.x;
    if (i < HIP_DIM_M && 0 < HIP_DIM_N && 0 < HIP_DIM_K) output[i * HIP_DIM_N] = bias[0];
}
"""
        variant = HIPRegimeVariant(
            regime_id="tall_long_k",
            hip_source=hip_src,
            launch_spec=HIPLaunchSpec("mbs_tall_v1", (256, 1, 1), ("ceildiv(N, 64)", "ceildiv(M, 128)", 1), 16384),
            primitive_id="mmac_f16_in_f32_acc_dual_round_epilogue",
            round_index=1,
        )
        updated = portfolio.with_variant(variant)
        mock_cc = MockHipccBackend()

        with tempfile.TemporaryDirectory() as tmp:
            pkg, isa_map = export_portfolio_device_package(
                updated, cases, g0_graphs, Path(tmp), compiler=mock_cc, candidate_manifest_sha256="a" * 64
            )
            self.assertEqual(len(pkg["cases"]), 10)
            self.assertIn("tall_long_k", isa_map)
            self.assertEqual(len(mock_cc.calls), 2)  # Only M02 and L04 compiled!
            for key, case_row in pkg["cases"].items():
                checked_graph(case_row["graph"], len(case_row["io"]))
                if case_row["regime_id"] != "tall_long_k":
                    self.assertEqual(case_row["graph"], g0_graphs[key])
                else:
                    self.assertEqual(case_row["graph"]["calls"][0]["symbol"], "mbs_tall_v1")


if __name__ == "__main__":
    unittest.main()
