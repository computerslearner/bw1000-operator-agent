"""Tests for frozen 2b1d4ef G0 seed extraction and Gate 0 BW1000 gfx936 static verifier."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from optimization import hip_seed_extractor as seeds
from optimization.hip_multishape import HIPLaunchSpec, HIPRegimeVariant, partition_task_shapes
from optimization.hip_seed_extractor import (
    build_task_abi_contract,
    load_frozen_g0_bundle,
    load_frozen_release,
)
from optimization.hip_verifier import preflight_hip_variant
from optimization.shape_registry import task_shapes


class TestHipSeedAndVerifier(unittest.TestCase):
    def test_shared_archive_requires_digest_even_when_default_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            main = Path(tmp).resolve()
            linked = main / "linked"
            linked.mkdir()
            gitdir = main / ".git/worktrees/linked"
            gitdir.mkdir(parents=True)
            (gitdir / "commondir").write_text("../..")
            (linked / ".git").write_text("gitdir: ../.git/worktrees/linked")
            default = linked / "archive.tar.gz"
            (main / default.name).write_bytes(b"wrong contents")
            with patch.object(seeds, "ROOT", linked), patch.object(seeds, "DEFAULT_FREEZE_ARCHIVE", default):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    seeds.load_frozen_release(default, verify_digest=False)
                explicit = linked / "explicit.tar.gz"
                with self.assertRaises(FileNotFoundError):
                    seeds.load_frozen_release(explicit)
                default.write_bytes(b"bad local archive")
                with self.assertRaisesRegex(ValueError, "frozen archive SHA-256 mismatch"):
                    seeds.load_frozen_release(default)

    def test_load_all_ten_frozen_2b1d4ef_g0_seeds_and_abis(self):
        release = load_frozen_release(verify_digest=True)
        self.assertEqual(len(release["tasks"]), 10)
        for tk in sorted(release["tasks"]):
            g0 = load_frozen_g0_bundle(tk, verify_digest=False)
            self.assertEqual(g0["g0_candidate_id"], release["tasks"][tk]["g0"])
            self.assertIn("def build(", g0["source_py"])
            abi = build_task_abi_contract(tk)
            self.assertEqual(abi.task_key, tk)
            self.assertGreaterEqual(len(abi.args), 2)

        # Spot-check critical multi-tensor & mixed-precision ABIs
        red_abi = build_task_abi_contract("reduce_sum_v1")
        self.assertEqual([a.dtype for a in red_abi.args], ["float16", "float32"])
        mbs_abi = build_task_abi_contract("matmul_bias_silu_v1")
        self.assertEqual([a.name for a in mbs_abi.args], ["a", "b", "bias", "output"])
        self.assertTrue(any("c and d" in r for r in mbs_abi.precision_rules))

    def test_gate0_accepts_valid_gfx936_multishape_kernel(self):
        abi = build_task_abi_contract("matmul_bias_silu_v1")
        rows = partition_task_shapes("matmul_bias_silu_v1", task_shapes("matmul_bias_silu_v1"))["tall_long_k"]
        valid_hip = """#include "hip_shape_abi.h"
extern "C" __global__ void mbs_tall_gfx936(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    const __half* __restrict__ bias,
    __half* __restrict__ output) {
    int m_idx = blockIdx.y * 128 + threadIdx.x;
    int n_idx = blockIdx.x * 64;
    if (m_idx < HIP_DIM_M && n_idx < HIP_DIM_N) {
        float acc = 0.0f;
        for (int k = 0; k < HIP_DIM_K; ++k) {
            acc += hlk_f16_to_f32(a[m_idx * HIP_DIM_K + k]) * hlk_f16_to_f32(b[k * HIP_DIM_N + n_idx]);
        }
        __half c = hlk_f32_to_f16_rn(acc);
        __half d = hlk_f32_to_f16_rn(hlk_f16_to_f32(c) + hlk_f16_to_f32(bias[n_idx]));
        float v = hlk_f16_to_f32(d);
        output[m_idx * HIP_DIM_N + n_idx] = hlk_f32_to_f16_rn(v / (1.0f + expf(-v)));
    }
}
"""
        variant = HIPRegimeVariant(
            regime_id="tall_long_k",
            hip_source=valid_hip,
            launch_spec=HIPLaunchSpec(
                symbol="mbs_tall_gfx936",
                block=(256, 1, 1),
                grid_expr=("ceildiv(N, 64)", "ceildiv(M, 128)", 1),
                shared_bytes_expr=16384,
            ),
            primitive_id="mmac_f16_in_f32_acc_dual_round_epilogue",
        )
        report = preflight_hip_variant(abi, variant, rows)
        self.assertTrue(report.passed, f"expected pass, got errors: {report.errors}")
        self.assertIn("unseen_probe", report.resolved_launches)

    def test_gate0_blocks_cuda_cdna_wave32_abi_const_and_hardcoding(self):
        red_abi = build_task_abi_contract("reduce_sum_v1")
        red_rows = partition_task_shapes("reduce_sum_v1", task_shapes("reduce_sum_v1"))["wide_aligned"]

        # 1. Wave32 half-reduction bug (missing offset=32) + CUDA __shfl_down_sync + 0xffffffff
        bad_wave32 = """extern "C" __global__ void red_bad(const __half* __restrict__ x, float* __restrict__ output) {
    float val = __half2float(x[threadIdx.x % HIP_DIM_N]);
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    if (threadIdx.x == 0) output[blockIdx.x] = val;
}
"""
        v1 = HIPRegimeVariant("wide_aligned", bad_wave32, HIPLaunchSpec("red_bad", (256, 1, 1), ("M", 1, 1)), "wave64_shfl_xor_tree_reduce")
        r1 = preflight_hip_variant(red_abi, v1, red_rows)
        codes1 = {e["code"] for e in r1.errors}
        self.assertFalse(r1.passed)
        self.assertIn("CUDA_SHFL_SYNC_FORBIDDEN", codes1)
        self.assertIn("CUDA_32BIT_MASK_SUSPECT", codes1)

        # 2. Pure HIP __shfl_down starting at 16 without 32 -> WAVE32_HALF_REDUCTION_ON_WAVE64
        bad_half = """extern "C" __global__ void red_half(const __half* __restrict__ x, float* __restrict__ output) {
    float val = __half2float(x[threadIdx.x % HIP_DIM_N]);
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down(val, offset);
    }
    if (threadIdx.x == 0) output[blockIdx.x] = val;
}
"""
        v2 = HIPRegimeVariant("wide_aligned", bad_half, HIPLaunchSpec("red_half", (256, 1, 1), ("M", 1, 1)), "wave64_shfl_xor_tree_reduce")
        r2 = preflight_hip_variant(red_abi, v2, red_rows)
        self.assertIn("WAVE32_HALF_REDUCTION_ON_WAVE64", {e["code"] for e in r2.errors})

        # 3. AMD CDNA MFMA hallucination + scalar int M parameter + const input mutation + hardcoded single shape
        mm_abi = build_task_abi_contract("matmul_v1")
        mm_rows = partition_task_shapes("matmul_v1", task_shapes("matmul_v1"))["tall_long_k"]
        bad_cdna = """__global__ void mm_bad(__half* a, const __half* b, __half* output, int M) {
    a[0] = b[0];
    b[0] = a[0];
    int limit = 4096;
    auto res = __builtin_amdgcn_mfma_f32_16x16x16f16(0, 0, 0, 0, 0, 0);
    if (threadIdx.x < HIP_DIM_M && threadIdx.x < limit) output[0] = a[0];
}
"""
        v3 = HIPRegimeVariant("tall_long_k", bad_cdna, HIPLaunchSpec("mm_bad", (128, 1, 1), ("ceildiv(N,64)", "ceildiv(M,64)", 1), 80000), "lds_pad_b128_double_buffer")
        r3 = preflight_hip_variant(mm_abi, v3, mm_rows)
        codes3 = {e["code"] for e in r3.errors}
        self.assertIn("MISSING_EXTERN_C", codes3)
        self.assertIn("CDNA_MFMA_UNSUPPORTED_ON_GFX936", codes3)
        self.assertIn("SINGLE_SHAPE_HARDCODED_DIMENSION", codes3)
        self.assertIn("INVALID_LAUNCH_SPEC", codes3)  # shared > 65536

        # 4. Explicit scalar parameter & const mutation with extern "C"
        bad_abi = """extern "C" __global__ void mm_abi(const __half* a, const __half* b, __half* output) {
    a[threadIdx.x] = __float2half(0.0f);
    if (threadIdx.x < HIP_DIM_M) output[0] = b[0];
}
"""
        v4 = HIPRegimeVariant("tall_long_k", bad_abi, HIPLaunchSpec("mm_abi", (128, 1, 1), ("ceildiv(N,64)", "ceildiv(M,64)", 1)), "lds_pad_b128_double_buffer")
        r4 = preflight_hip_variant(mm_abi, v4, mm_rows)
        self.assertIn("CONST_INPUT_MUTATION", {e["code"] for e in r4.errors})


if __name__ == "__main__":
    unittest.main()
