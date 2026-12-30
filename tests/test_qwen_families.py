import unittest

from optimization.hip_seed_extractor import build_task_abi_contract
from optimization.hip_verifier import preflight_hip_variant
from optimization.shape_registry import load_shape_spec, task_shapes
from scripts.run_qwen_families import (
    FUSED, FUSED_OPTIONS, SPEC, SPLITS, fuse_variant, partition_task_shapes, pick, shape_ids,
)


class FamiliesTests(unittest.TestCase):
    def test_fused_splits_and_precision(self):
        abi = build_task_abi_contract(FUSED, shape_spec=SPEC)
        rows = task_shapes(FUSED, spec=load_shape_spec(SPEC))
        groups = partition_task_shapes(FUSED, rows, custom_splits=SPLITS)
        self.assertEqual(shape_ids(groups)["wide_long_k_deep"], ["L03"])
        self.assertEqual(shape_ids(groups)["tall_long_k_deep"], ["L04"])
        for name in FUSED_OPTIONS:
            for rule in SPLITS:
                rid = rule["child_regime"]
                v = fuse_variant(name, rid)
                self.assertIn("hlk_dual_round_bias_silu_f16", v.hip_source)
                self.assertIn("hlk_mmac_f32_16x16x8_f32", v.hip_source)
                self.assertTrue(preflight_hip_variant(abi, v, groups[rid], custom_splits=SPLITS).passed)

    def test_ineligible_or_missing_is_never_selected(self):
        results = {"a": {"regimes": {"x": {"recommend_history": False}}},
                   "b": {"regimes": {"y": {"recommend_history": True,
                        "shapes": {"M": {"speedups": [1.1] * 3}}}}}}
        self.assertEqual(pick(results, ["x", "y", "z"]), {"y": "b"})
