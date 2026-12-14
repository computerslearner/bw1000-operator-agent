import sys
import unittest
from pathlib import Path

WEEK5_DIR = Path(__file__).resolve().parents[2]
if str(WEEK5_DIR) not in sys.path:
    sys.path.insert(0, str(WEEK5_DIR))

from opt_engine.hip_direct_backend import (
    generate_hip_mmac_source,
    generate_hip_reduce_source,
    validate_hip_mmac_cfg,
    validate_hip_reduce_cfg,
)


class HipDirectBackendTests(unittest.TestCase):
    def test_generate_hip_reduce_source_contains_vec4_alignment_peeling_and_wave64_shfl(self):
        src = generate_hip_reduce_source(
            low_m_short_cfg={"threads": 256, "unroll_vec4": 1, "use_vec4": True},
            low_m_long_cfg={"threads": 512, "unroll_vec4": 2, "use_vec4": True},
            high_m_short_cfg={"threads": 64, "unroll_vec4": 2, "use_vec4": True},
            high_m_long_cfg={"threads": 256, "unroll_vec4": 2, "use_vec4": True},
            cu_threshold_rows=80,
            long_col_threshold=8192,
        )
        self.assertIn("const float4* __restrict__ vec_ptr", src)
        self.assertIn("__shfl_xor(val, 32, 64)", src)
        self.assertIn("misalign_floats", src)
        self.assertIn("if constexpr (BLOCK_THREADS <= 64)", src)
        self.assertIn("launch_cfg<512, 2, true>", src)
        self.assertIn("launch_cfg<64, 2, true>", src)

    def test_validate_hip_reduce_cfg_rejects_invalid_threads_or_unroll(self):
        with self.assertRaises(ValueError):
            validate_hip_reduce_cfg({"threads": 96, "unroll_vec4": 1})
        with self.assertRaises(ValueError):
            validate_hip_reduce_cfg({"threads": 256, "unroll_vec4": 3})

    def test_generate_hip_mmac_source_contains_transposed_b_lds_prefetch_and_tail(self):
        src = generate_hip_mmac_source(
            mid_cfg={"tile_m": 64, "tile_n": 64, "tile_k": 32, "warps_m": 2, "warps_n": 2, "panel_size": 4, "reg_prefetch": True},
            large_cfg={"tile_m": 128, "tile_n": 128, "tile_k": 32, "warps_m": 2, "warps_n": 2, "panel_size": 8, "reg_prefetch": True},
            cu_threshold_blocks_128=80,
        )
        self.assertIn("__builtin_amdgcn_mmac_f32_16x16x16f16", src)
        self.assertIn("B_lds[BUFS][BK][STRIDE_B]", src)
        self.assertIn("hip_mmac_gemm_tail_kernel", src)
        self.assertIn("launch_mmac<128, 128, 32, 2, 2, 8, true>", src)

    def test_validate_hip_mmac_cfg_rejects_lds_over_64kib(self):
        with self.assertRaises(ValueError):
            validate_hip_mmac_cfg({"tile_m": 256, "tile_n": 256, "tile_k": 64, "warps_m": 2, "warps_n": 2})


if __name__ == "__main__":
    unittest.main()
