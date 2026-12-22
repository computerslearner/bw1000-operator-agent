"""Tests for multi-shape geometric regime routing, symbolic launch evaluation, and CandidateStore synthesis."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from optimization.candidates import CandidateStore, verify_bundle
from optimization.hip_multishape import (
    HIPLaunchSpec,
    HIPRegimeVariant,
    classify_operator_shape,
    eval_launch_dim,
    load_hip_regime_config,
    partition_task_shapes,
    register_portfolio_bundle,
    synthesize_candidate_files,
    validate_custom_split,
)
from optimization.hip_seed_extractor import initialize_portfolio_from_frozen_g0
from optimization.shape_registry import load_shape_spec, task_shapes
from runner.contract import ROOT


class TestHipMultishape(unittest.TestCase):
    def test_eval_launch_dim_safe_expressions(self):
        syms = {"M": 257, "N": 1025, "K": 513, "NUMEL": 257 * 1025}
        self.assertEqual(eval_launch_dim("ceildiv(N, 64)", syms), 17)
        self.assertEqual(eval_launch_dim("ceildiv(M, 32)", syms), 9)
        self.assertEqual(eval_launch_dim("min(80, ceildiv(M, 4))", syms), 65)
        self.assertEqual(eval_launch_dim("max(1, M // 16)", syms), 16)
        self.assertEqual(eval_launch_dim(4, syms), 4)

    def test_eval_launch_dim_rejects_unsafe_and_invalid(self):
        syms = {"M": 256, "N": 512, "K": 256}
        for bad in (
            "__import__('os').system('echo hi')",
            "M / 2",
            "0",
            "-4",
            "UNKNOWN_VAR",
            "ceildiv(M, 0)",
        ):
            with self.assertRaises(ValueError):
                eval_launch_dim(bad, syms)

    def test_all_ten_v2_tasks_and_holdout_classify_cleanly(self):
        cfg = load_hip_regime_config()
        spec = load_shape_spec()
        self.assertEqual(len(spec["tasks"]), 10)
        for row in spec["tasks"]:
            tk = row["task_key"]
            grouped = partition_task_shapes(tk, row["shapes"], config=cfg)
            total = sum(len(v) for v in grouped.values())
            self.assertEqual(total, 10, f"expected 10 partitioned shapes for {tk}")

        # Verify matmul_bias_silu_v1 key regimes match BW1000 geometry
        mm_grouped = partition_task_shapes("matmul_bias_silu_v1", task_shapes("matmul_bias_silu_v1"), config=cfg)
        self.assertEqual([r["shape_id"] for r in mm_grouped["small_decode"]], ["S01", "S02"])
        self.assertEqual([r["shape_id"] for r in mm_grouped["irregular_tail"]], ["M04"])
        self.assertEqual([r["shape_id"] for r in mm_grouped["medium_cu_fill"]], ["M03", "L01"])
        self.assertEqual([r["shape_id"] for r in mm_grouped["wide_long_k"]], ["M01", "L03"])
        self.assertEqual([r["shape_id"] for r in mm_grouped["tall_long_k"]], ["M02", "L04"])
        self.assertEqual([r["shape_id"] for r in mm_grouped["large_square"]], ["L02"])

        # Verify unseen holdout shapes also classify cleanly without exact-dims tables
        holdout_path = ROOT / "configs/paired_agent_holdout_v1.json"
        holdout_spec = load_shape_spec(holdout_path)
        for row in holdout_spec["tasks"]:
            tk = row["task_key"]
            for s in row["shapes"]:
                info = classify_operator_shape(tk, s["values"], config=cfg)
                self.assertTrue(info["regime_id"])

    def test_custom_split_forbids_exact_point_equality(self):
        valid = validate_custom_split({
            "parent_regime": "tall_long_k",
            "child_regime": "tall_long_k_k_high",
            "expr": "K",
            "op": ">=",
            "threshold": 2048,
        })
        self.assertEqual(valid["op"], ">=")
        route_l04 = classify_operator_shape("matmul_v1", [4096, 512, 4096], custom_splits=[valid])
        route_m02 = classify_operator_shape("matmul_v1", [2048, 128, 512], custom_splits=[valid])
        self.assertEqual(route_l04["regime_id"], "tall_long_k_k_high")
        self.assertEqual(route_m02["regime_id"], "tall_long_k")

        with self.assertRaises(ValueError):
            validate_custom_split({
                "parent_regime": "irregular_tail",
                "child_regime": "only_m04",
                "expr": "M",
                "op": "==",
                "threshold": 257,
            })

    def test_synthesize_candidate_bundle_passes_candidate_store(self):
        portfolio = initialize_portfolio_from_frozen_g0("matmul_bias_silu_v1")
        hip_src = """#include "hip_shape_abi.h"
extern "C" __global__ void matmul_bias_silu_tall_hip(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    const __half* __restrict__ bias,
    __half* __restrict__ output) {
    int row = blockIdx.y * 64 + threadIdx.x;
    if (row < HIP_DIM_M && 0 < HIP_DIM_N && 0 < HIP_DIM_K) {
        output[row * HIP_DIM_N] = hlk_f32_to_f16_rn(hlk_f16_to_f32(bias[0]));
    }
}
"""
        variant = HIPRegimeVariant(
            regime_id="tall_long_k",
            hip_source=hip_src,
            launch_spec=HIPLaunchSpec(
                symbol="matmul_bias_silu_tall_hip",
                block=(256, 1, 1),
                grid_expr=("ceildiv(N, 64)", "ceildiv(M, 128)", 1),
                shared_bytes_expr=16384,
            ),
            primitive_id="mmac_f16_in_f32_acc_dual_round_epilogue",
            round_index=1,
        )
        updated = portfolio.with_variant(variant)
        files = synthesize_candidate_files(updated)
        self.assertIn("generated.py", files)
        self.assertIn("g0_fallback.py", files)
        self.assertIn("hip_portfolio_config.py", files)
        self.assertIn("include/hip_shape_abi.h", files)
        self.assertIn("kernels/tall_long_k.hip", files)
        self.assertFalse(any(name.endswith(".json") for name in files))

        with tempfile.TemporaryDirectory() as tmp:
            store = CandidateStore(Path(tmp))
            bundle = register_portfolio_bundle(
                store,
                updated,
                shape_spec="configs/thesis_dev_v2_shapes.json",
            )
            verified = verify_bundle(
                bundle.directory,
                candidate_id=bundle.id,
                task_key="matmul_bias_silu_v1",
                task_hash=portfolio.task_hash,
                manifest_sha256=bundle.manifest_sha256,
            )
            self.assertEqual(verified.id, bundle.id)


if __name__ == "__main__":
    unittest.main()
