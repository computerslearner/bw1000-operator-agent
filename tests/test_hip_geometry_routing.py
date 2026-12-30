"""Unit tests for P2 geometry-only feature extraction, rule-tree validation, and routing probes."""
import unittest

from optimization.hip_geometry_routing import (
    check_routing_invariance,
    extract_geometry_features,
    generate_routing_probes,
    validate_rule_tree,
)


class GeometryRoutingTests(unittest.TestCase):
    def setUp(self):
        self.reduce_shapes = [
            {"shape_id": "S01", "values": [1, 128]},
            {"shape_id": "S02", "values": [16, 256]},
            {"shape_id": "M01", "values": [128, 1024]},
            {"shape_id": "M02", "values": [256, 2048]},
            {"shape_id": "M03", "values": [4096, 1024]},
            {"shape_id": "M04", "values": [257, 1003]},
            {"shape_id": "L01", "values": [512, 4096]},
            {"shape_id": "L02", "values": [2048, 4096]},
            {"shape_id": "L03", "values": [1024, 256]},
            {"shape_id": "L04", "values": [2048, 8192]},
        ]

    def test_features_ignore_shape_ids_and_detect_offset_alignment(self):
        aligned = extract_geometry_features("reduce_sum_v1", [16, 256], base_ptr_mod16=0)
        shifted = extract_geometry_features("reduce_sum_v1", [16, 256], base_ptr_mod16=2)
        self.assertTrue(aligned["vec16b_aligned"])
        self.assertFalse(shifted["vec16b_aligned"])
        self.assertEqual(shifted["effective_row_stride_mod_16"], 2)
        self.assertNotIn("shape_id", aligned)

    def test_valid_two_geometry_split_and_invariance(self):
        rules = [{"parent_regime": "wide_aligned", "child_regime": "wide_huge", "expr": "M * N", "op": ">=", "threshold": 4194304}]
        out = validate_rule_tree("reduce_sum_v1", rules, self.reduce_shapes)
        self.assertEqual(len(out), 1)
        self.assertTrue(check_routing_invariance("reduce_sum_v1", out, self.reduce_shapes))
        probes = generate_routing_probes("reduce_sum_v1", out, self.reduce_shapes)
        self.assertGreater(len(probes), len(self.reduce_shapes))
        self.assertTrue(all(p["regime_id"] for p in probes))

    def test_forbids_single_point_squeezing_calls_and_excess_splits(self):
        squeeze = [{"parent_regime": "wide_aligned", "child_regime": "just_one", "expr": "N", "op": ">=", "threshold": 8192}]
        with self.assertRaisesRegex(ValueError, "single-point squeezing"):
            validate_rule_tree("reduce_sum_v1", squeeze, self.reduce_shapes)
        too_many = [
            {"parent_regime": "wide_aligned", "child_regime": "c1", "expr": "N", "op": ">", "threshold": 2048},
            {"parent_regime": "c1", "child_regime": "c2", "expr": "M", "op": ">", "threshold": 512},
            {"parent_regime": "c2", "child_regime": "c3", "expr": "M", "op": ">", "threshold": 1024},
        ]
        with self.assertRaisesRegex(ValueError, "at most 2 splits"):
            validate_rule_tree("reduce_sum_v1", too_many, self.reduce_shapes)
        for bad_expr in ("hash(M)", "M == 2048", "M + 0 if M > 1 else 2", "M + N + M + N + M"):
            with self.assertRaises(ValueError):
                validate_rule_tree(
                    "reduce_sum_v1",
                    [{"parent_regime": "wide_aligned", "child_regime": "bad", "expr": bad_expr, "op": ">", "threshold": 1}],
                    self.reduce_shapes,
                )

    def test_rejects_duplicate_geometry_bypass_and_unknown_symbol(self):
        dup_shapes = self.reduce_shapes + [{"shape_id": "DUP", "values": [2048, 8192]}]
        squeeze = [{"parent_regime": "wide_aligned", "child_regime": "dup_only", "expr": "N", "op": ">=", "threshold": 8192}]
        with self.assertRaisesRegex(ValueError, "only 1 distinct"):
            validate_rule_tree("reduce_sum_v1", squeeze, dup_shapes)
        with self.assertRaisesRegex(ValueError, "unknown or disallowed symbol"):
            validate_rule_tree(
                "reduce_sum_v1",
                [{"parent_regime": "wide_aligned", "child_regime": "bad", "expr": "K", "op": ">", "threshold": 1}],
                self.reduce_shapes,
            )


if __name__ == "__main__":
    unittest.main()
