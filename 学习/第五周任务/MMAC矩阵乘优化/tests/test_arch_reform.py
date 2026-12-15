"""Unit tests for the 3 architectural reforms:
1. Pre-launch hardware resource estimator (LDS, resident blocks/CU, CU occupancy warnings)
2. Parameterized config pre-filter for deterministic micro-sweep
3. Per-shape best auto-composer generating clean, non-hardcoded TileLang MMAC source
"""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

MMAC_DIR = Path(__file__).resolve().parents[1] / "harness_mmac"
REDUCE_DIR = Path(__file__).resolve().parents[2] / "ReduceSum结构优化" / "harness_v5"
for _p in (str(MMAC_DIR), str(REDUCE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(REDUCE_DIR))
        sys.path.insert(0, str(MMAC_DIR))


class ArchReformTests(unittest.TestCase):
    def test_resource_estimator_warns_when_double_buffer_halves_cu_residency(self):
        import resource_estimator as re_mod

        est_c1 = re_mod.estimate_mmac_resources(
            m=2048, k=2048, n=2048,
            tile_m=128, tile_n=128, tile_k=32,
            threads=256, num_stages=2,
        )
        self.assertEqual(est_c1["lds_bytes"], 32768)
        self.assertEqual(est_c1["max_blocks_per_cu"], 2)
        self.assertTrue(any("lds_halves_residency" in w for w in est_c1["warnings"]))

    def test_resource_estimator_shows_tile_k16_pipelined_keeps_16kib_lds(self):
        import resource_estimator as re_mod

        est_k16 = re_mod.estimate_mmac_resources(
            m=2048, k=2048, n=2048,
            tile_m=128, tile_n=128, tile_k=16,
            threads=256, num_stages=2,
        )
        self.assertEqual(est_k16["lds_bytes"], 16384)
        self.assertEqual(est_k16["max_blocks_per_cu"], 4)
        self.assertEqual(est_k16["warnings"], [])

    def test_resource_estimator_flags_cu_underfill_on_1024_mmac128(self):
        import resource_estimator as re_mod

        est_1024 = re_mod.estimate_mmac_resources(
            m=1024, k=1024, n=1024,
            tile_m=128, tile_n=128, tile_k=32,
            threads=256, num_stages=1,
        )
        self.assertEqual(est_1024["grid_blocks"], 64)
        self.assertTrue(any("underfills_80_cu" in w for w in est_1024["warnings"]))

    def test_resource_estimator_rejects_illegal_lds_over_64kib(self):
        import resource_estimator as re_mod

        est_bad = re_mod.estimate_mmac_resources(
            m=2048, k=2048, n=2048,
            tile_m=128, tile_n=128, tile_k=64,
            threads=256, num_stages=3,
        )
        self.assertFalse(est_bad["feasible"])
        self.assertTrue(any("exceeds_64kib_lds" in w for w in est_bad["warnings"]))

    def test_dispatch_composer_generates_valid_non_hardcoded_source(self):
        import dispatch_composer as dc
        import structural_validator as sv

        mid_cfg = {"tile_m": 128, "tile_n": 64, "tile_k": 32, "threads": 256, "num_stages": 1, "swizzle": True}
        large_cfg = {"tile_m": 128, "tile_n": 128, "tile_k": 16, "threads": 256, "num_stages": 2, "swizzle": True}
        src = dc.compose_mmac_source(mid_cfg=mid_cfg, large_cfg=large_cfg, cu_threshold_blocks_128=80)
        tree = ast.parse(src, filename="composed.py")
        errs = sv._check_ast_safety(tree, require_tail_guard=False)
        self.assertEqual(errs, [], f"Composed source failed AST safety: {errs}")
        self.assertIn("T.Pipelined", src)
        self.assertIn("T.serial", src)
        self.assertIn("_GFX936_FP16_MMAC", src)

    def test_dispatch_composer_rejects_invalid_tile_config(self):
        import dispatch_composer as dc

        bad_cfg = {"tile_m": 128, "tile_n": 128, "tile_k": 64, "threads": 256, "num_stages": 3, "swizzle": True}
        with self.assertRaises(ValueError):
            dc.compose_mmac_source(mid_cfg=bad_cfg, large_cfg=bad_cfg)

    def test_dispatch_composer_emits_use_swizzle_warp_policy_k_pack_and_vec_epilogue(self):
        import dispatch_composer as dc
        import structural_validator as sv

        mid_cfg = {
            "tile_m": 64, "tile_n": 64, "tile_k": 32, "threads": 128, "num_stages": 1, "swizzle": True,
            "panel_size": 4, "warp_policy": "FullRow", "k_pack": 2, "vec_epilogue": True,
        }
        large_cfg = {
            "tile_m": 128, "tile_n": 256, "tile_k": 32, "threads": 512, "num_stages": 1, "swizzle": True,
            "panel_size": 8, "warp_policy": "Square", "k_pack": 2, "vec_epilogue": True,
        }
        src = dc.compose_mmac_source(mid_cfg=mid_cfg, large_cfg=large_cfg, cu_threshold_blocks_128=160)
        tree = ast.parse(src, filename="composed_adv.py")
        errs = sv._check_ast_safety(tree, require_tail_guard=False)
        self.assertEqual(errs, [], f"Advanced composed source failed AST safety: {errs}")
        self.assertIn("T.use_swizzle(panel_size=8)", src)
        self.assertIn("T.GemmWarpPolicy.FullRow", src)
        self.assertIn("k_pack=2", src)
        self.assertIn("T.copy(acc, C[bm * 128, bn * 256])", src)

    def test_compose_hybrid_mmac_source_passes_ast_safety_and_embeds_dual_backends(self):
        import dispatch_composer as dc
        import structural_validator as sv

        mid_cfg = {"tile_m": 64, "tile_n": 64, "tile_k": 32, "threads": 128, "num_stages": 1, "swizzle": True}
        large_cfg = {"tile_m": 128, "tile_n": 128, "tile_k": 32, "threads": 256, "num_stages": 1, "swizzle": False, "panel_size": 8}
        src = dc.compose_hybrid_mmac_source(mid_cfg=mid_cfg, large_cfg=large_cfg, cu_threshold_blocks_128=80)
        tree = ast.parse(src, filename="composed_hybrid.py")
        errs = sv._check_ast_safety(tree, require_tail_guard=False)
        self.assertEqual(errs, [], f"Hybrid composed source failed AST safety: {errs}")
        self.assertIn("HIP_SOURCE =", src)
        self.assertIn("_get_hip_fn(arch)", src)
        self.assertIn("half4_t A_lds[BM][A_STRIDE_H4]", src)
        self.assertIn("b_swizzle", src)
        self.assertIn("smem.C_epi", src)
        audit = sv.audit_compiled_hip(src, claimed_mechanism="mmac_shape_dispatch")
        self.assertGreater(audit["mmac_call_count"], 0)
        self.assertEqual(audit["claim_mismatches"], [])


if __name__ == "__main__":
    unittest.main()
