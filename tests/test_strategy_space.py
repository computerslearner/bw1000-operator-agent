import unittest

from optimization.strategy_space import (VERSION, build_strategy_space,
                                         validate_strategy_decision)


class StrategySpaceTests(unittest.TestCase):
    def setUp(self):
        self.route = {
            "allowed_mechanisms": ["memory_supply", "parallelism", "reduction_structure", "resource_pressure",
                                   "isa_path", "launch_overhead", "tail_handling"],
        }

    def test_layernorm_algorithm_menu_is_small_and_shape_aware(self):
        space = build_strategy_space(
            "layernorm_compat_v1", "algorithm_structure",
            shape_policy=[
                {"shape_id": "D04", "shape_class": "wide_rows"},
                {"shape_id": "D07", "shape_class": "irregular_tail"},
            ],
            hardware_route=self.route,
        )
        self.assertEqual(space["version"], VERSION)
        self.assertLessEqual(len(space["strategies"]), 3)
        cache = next(row for row in space["strategies"] if row["id"] == "ln.cache_reuse")
        self.assertEqual(cache["available_shape_ids"], ["D04"])

    def test_decision_requires_registered_strategy_and_axis(self):
        space = build_strategy_space(
            "layernorm_compat_v1", "algorithm_structure",
            shape_policy=[{"shape_id": "D04", "shape_class": "wide_rows"}],
            hardware_route=self.route,
        )
        decision = {
            "strategy_id": "ln.cache_reuse",
            "shape_ids": ["D04"],
            "mechanism": "memory_supply",
            "hardware_plan": {"single_change": {"axis": "reduction_structure"}},
        }
        validate_strategy_decision(decision, space, shape_ids=["D04"])

    def test_wrong_mechanism_is_rejected(self):
        space = build_strategy_space(
            "layernorm_compat_v1", "algorithm_structure",
            shape_policy=[{"shape_id": "D04", "shape_class": "wide_rows"}],
            hardware_route=self.route,
        )
        decision = {
            "strategy_id": "ln.cache_reuse",
            "shape_ids": ["D04"],
            "mechanism": "parallelism",
            "hardware_plan": {"single_change": {"axis": "reduction_structure"}},
        }
        with self.assertRaises(ValueError):
            validate_strategy_decision(decision, space, shape_ids=["D04"])

    def test_all_stages_keep_registered_hardware_mechanisms(self):
        for stage in ("algorithm_structure", "parallel_mapping", "tiling_resource",
                      "memory_pipeline", "dispatch_validation"):
            with self.subTest(stage=stage):
                space = build_strategy_space(
                    "layernorm_compat_v1", stage,
                    shape_policy=[
                        {"shape_id": "D04", "shape_class": "large",
                         "shape_bucket": "large", "dimensions": {"rows": 512, "width": 4096}},
                        {"shape_id": "D07", "shape_class": "irregular_tail",
                         "shape_bucket": "medium", "dimensions": {"rows": 257, "width": 1003},
                         "tail": {"rows": 1, "width": 3}},
                    ],
                    hardware_route=self.route,
                )
                self.assertTrue(space["strategies"])
                self.assertTrue(all(row["available_shape_ids"] for row in space["strategies"]))
                self.assertTrue(all(row["mechanism"] in self.route["allowed_mechanisms"]
                                    for row in space["strategies"]))

    def test_shape_predicate_rejects_unregistered_or_duplicate_shapes(self):
        space = build_strategy_space(
            "layernorm_compat_v1", "algorithm_structure",
            shape_policy=[{"shape_id": "D04", "shape_class": "large",
                           "dimensions": {"rows": 512, "width": 4096}}],
            hardware_route=self.route,
        )
        decision = {
            "strategy_id": "ln.cache_reuse",
            "shape_ids": ["D04", "D04"],
            "mechanism": "memory_supply",
            "hardware_plan": {"single_change": {"axis": "reduction_structure"}},
        }
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_strategy_decision(decision, space, shape_ids=["D04"])
        decision["shape_ids"] = ["D99"]
        with self.assertRaisesRegex(ValueError, "unregistered"):
            validate_strategy_decision(decision, space, shape_ids=["D04"])

