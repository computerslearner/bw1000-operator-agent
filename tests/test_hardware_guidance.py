import unittest

from agent.operator_skills import hardware_route
from optimization.hardware_guidance import build_hardware_plan, shape_guidance, target_speedup_policy


class HardwareGuidanceTests(unittest.TestCase):
    def test_all_v2_shapes_have_guidance(self):
        from agent.operator_skills import operator_prior
        from optimization.shape_registry import load_shape_spec
        count = 0
        for item in load_shape_spec()["tasks"]:
            task = item["task_key"]
            prior = operator_prior(task)
            for row in item["shapes"]:
                plan = shape_guidance(self.snapshot(), task, row)
                self.assertNotEqual(plan["task_family"], "unknown")
                self.assertTrue(prior["guidance"])
                self.assertTrue(plan.get("resource_candidates") or plan.get("tile_candidates"))
                if task == "swiglu_fp16_v1":
                    t, i = row["values"]
                    self.assertEqual(plan["elements"], t*i)
                    tile = plan["threads"] * plan["vector_width_prediction"]
                    self.assertEqual(plan["grid_blocks"], (t*i+tile-1)//tile)
                count += 1
        self.assertEqual(count, 100)

    def snapshot(self):
        return {
            "identity": {
                "product": "BW1000_H",
                "arch": "gfx936:sramecc+:xnack-",
                "arch_family": "gfx936",
                "wavefront_size": 64,
                "compute_units": 80,
                "pci_bus_id": "0000:86:00.0",
            },
            "limits": {
                "max_threads_per_block": 1024,
                "max_threads_per_compute_unit": 2560,
                "lds_bytes_per_block": 65536,
                "lds_bytes_per_compute_unit": 65536,
                "registers_per_block": 196608,
            },
            "memory": {
                "memory_clock_khz": 1800000,
                "memory_bus_width_bits": 4096,
                "theoretical_bandwidth_bytes_per_second": 1843200000000,
            },
            "kernel_dynamic": {
                "mmac_instructions": None,
                "occupancy": None,
                "dram_bytes": None,
            },
        }

    def test_matmul_derives_shape_specific_budget(self):
        result = shape_guidance(self.snapshot(), "matmul_v1", {
            "shape_id": "D05", "M": 512, "N": 4096, "K": 512, "dtype": "float16",
        })
        self.assertEqual(result["shape_class"], "medium")
        self.assertEqual(result["base_geometry"]["waves_per_block"], 2)
        self.assertEqual(result["base_geometry"]["lds_bytes"], 16384)
        self.assertGreater(result["arithmetic_intensity_flop_per_byte"], 100)
        self.assertEqual(result["bottleneck"]["source"], "prediction")
        self.assertIn("mmac_instructions", result["bottleneck"]["unknown_dynamic"])

    def test_plan_covers_registered_shapes_and_freezes_target(self):
        result = build_hardware_plan(self.snapshot(), "rmsnorm_v1", [
            {"shape_id": "D01", "M": 1, "N": 128},
            {"shape_id": "D05", "M": 4096, "N": 256},
        ], target_speedup=1.5)
        self.assertEqual(result["version"], "hcu-hardware-guidance-v1")
        self.assertEqual([row["shape_id"] for row in result["shape_policy"]], ["D01", "D05"])
        self.assertEqual(result["target_speedup"], 1.5)
        self.assertIn("one mechanism family", " ".join(result["stage_rules"]))

    def test_target_policy_is_per_shape(self):
        result = target_speedup_policy({"D01": 1.6, "D05": 1.2})
        self.assertFalse(result["all_shapes_qualified"])
        self.assertEqual(result["shapes"]["D01"]["status"], "qualified")
        self.assertEqual(result["shapes"]["D05"]["status"], "infeasible")

    def test_row_guidance_contains_shape_dispatch_and_tail_strategy(self):
        result = shape_guidance(self.snapshot(), "rmsnorm_v1", {
            "shape_id": "M04", "M": 257, "N": 1003, "dtype": "float16",
        })
        self.assertEqual(result["shape_family"], "irregular_tail")
        self.assertEqual(result["tail_strategy"], "split_main_and_residual_rows")
        self.assertEqual(result["dispatch_plan"]["source"], "prediction")

    def test_softmax_storage_prediction_and_stage_scope(self):
        from optimization.stage_protocol import build_stage_card
        for width, slots in ((8192, 64), (1003, 8), (97, 1)):
            plan = shape_guidance(self.snapshot(), "softmax_v1", {"M": 257, "N": width})
            self.assertEqual(plan["logical_bytes_per_call"], 257 * width * 4)
            storage = plan["exponential_storage"]
            self.assertEqual(storage["source"], "prediction")
            rows = {r["lanes_per_row"]: r for r in storage["by_lanes"]}
            self.assertEqual(rows[128]["slots_per_lane"], slots)
            self.assertEqual(rows[128]["two_fp32_fragments_bytes_per_lane"], slots * 8)
            self.assertEqual(rows[256]["one_fp32_fragment_bytes_per_lane"], max(1, slots // 2) * 4)
        for stage, task, expected in (("memory_pipeline", "softmax_v1", True),
                                      ("parallel_mapping", "softmax_v1", False),
                                      ("memory_pipeline", "reduce_sum_v1", False)):
            card = build_stage_card(stage, task, ["L04"])
            self.assertEqual("exponential_storage" in card["allowed_changes"], expected)
        route = hardware_route("softmax_v1", self.snapshot())
        card = build_stage_card("algorithm_structure", "softmax_v1", ["L04"])
        self.assertIn("reduction_structure",
                      set(card["allowed_changes"]) & set(route["operator_constraints"]["allowed_axes"]))

    def test_operator_route_freezes_semantics_and_failure_checks(self):
        route = hardware_route("residual_rmsnorm_v1", self.snapshot(),
                               shape={"shape_id": "M04", "M": 257, "N": 1003})
        self.assertIn("fusion", route["operator_constraints"]["allowed_axes"])
        self.assertIn("U_lifetime", route["operator_constraints"]["failure_checks"])
        self.assertIn("residual_rounding_boundary", route["operator_constraints"]["locked_semantics"])


if __name__ == "__main__":
    unittest.main()
