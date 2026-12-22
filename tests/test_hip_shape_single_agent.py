import unittest

from agent.hip_single_agent import build_routed_context, parse_diagnosis, parse_strategy
from optimization.hip_metric_router import build_metric_card, route_shape_optimization
from optimization.hip_shape_regimes import describe_shape
from optimization.hip_skill_cards import get_skill_card, list_skill_cards


class HipShapeSingleAgentTests(unittest.TestCase):
    def test_reduce_sum_shapes_route_to_different_geometric_regimes(self):
        vector = describe_shape(
            task_key="reduce_sum_v1", shape_id="R04", dims=[4096, 4096],
            dtype="float32", layout="row_major", stage="prefill",
        )
        split = describe_shape(
            task_key="reduce_sum_v1", shape_id="L04", dims=[16, 16384],
            dtype="float32", layout="row_major", stage="prefill",
        )
        tail = describe_shape(
            task_key="reduce_sum_v1", shape_id="M04", dims=[257, 1025],
            dtype="float32", layout="row_major", stage="decode",
        )
        self.assertEqual(vector.regime_id, "long_reduction_many_rows")
        self.assertEqual(split.regime_id, "long_reduction_low_rows")
        self.assertEqual(tail.regime_id, "irregular_tail_reduction")

    def test_vector_and_split_routes_are_shape_conditioned(self):
        vector_shape = describe_shape(
            task_key="reduce_sum_v1", shape_id="R04", dims=[4096, 4096],
            dtype="float32", layout="row_major", stage="prefill",
        )
        split_shape = describe_shape(
            task_key="reduce_sum_v1", shape_id="L04", dims=[16, 16384],
            dtype="float32", layout="row_major", stage="prefill",
        )
        profile = {"static": {}, "timing": {"kernel_median_us": 10.0}, "dynamic": {}}
        vector_route = route_shape_optimization(descriptor=vector_shape, profile=profile)
        split_route = route_shape_optimization(descriptor=split_shape, profile=profile)
        self.assertEqual(vector_route.selected_skill, "measurement_required")
        # Vectorization is reserved for the aligned_vector regime. The many-row
        # regime must not silently inherit that choice.
        self.assertEqual(split_route.selected_skill, "reduce_sum_split_reduction")
        self.assertIn("cu_busy_percent", split_route.required_measurements)

    def test_aligned_vector_and_irregular_tail_routing(self):
        aligned = describe_shape(
            task_key="reduce_sum_v1", shape_id="A", dims=[128, 8192],
            dtype="float32", layout="row_major", stage="prefill",
        )
        irregular = describe_shape(
            task_key="reduce_sum_v1", shape_id="B", dims=[128, 8195],
            dtype="float32", layout="row_major", stage="prefill",
        )
        profile = {"static": {}, "timing": {}, "dynamic": {}}
        self.assertEqual(route_shape_optimization(descriptor=aligned, profile=profile).selected_skill,
                         "reduce_sum_vectorization")
        self.assertEqual(route_shape_optimization(descriptor=irregular, profile=profile).selected_skill,
                         "reduce_sum_tail_safe")

    def test_measured_cu_and_memory_routes_override_geometry_prediction(self):
        shape = describe_shape(
            task_key="reduce_sum_v1", shape_id="R", dims=[4096, 4096],
            dtype="float32", layout="row_major", stage="prefill",
        )
        low_cu = {"static": {}, "timing": {}, "dynamic": {"cu_busy_percent": 20.0}}
        memory = {"static": {}, "timing": {}, "dynamic": {"dram_bandwidth_utilization": 92.0}}
        self.assertEqual(route_shape_optimization(descriptor=shape, profile=low_cu).selected_skill,
                         "parallel_mapping_probe")
        self.assertEqual(route_shape_optimization(descriptor=shape, profile=memory).selected_skill,
                         "memory_pipeline_probe")

    def test_static_mmac_route_keeps_dynamic_unknown(self):
        shape = describe_shape(
            task_key="matmul_bias_silu_v1", shape_id="L04", dims=[4096, 512, 4096],
            dtype="float16", layout="row_major", stage="prefill",
        )
        profile = {
            "static": {"static_mmac_instructions": 0, "isa_summary": {"global_load_dwordx4": 1}},
            "timing": {"kernel_median_us": 3911.8},
            "dynamic": {"occupancy": "unknown", "dram_bytes": "unknown", "stall_reason": "unknown"},
        }
        route = route_shape_optimization(descriptor=shape, profile=profile)
        self.assertEqual(route.selected_skill, "matrix_instruction_probe")
        self.assertEqual(route.confidence, "measured_static_plus_hypothesis")
        self.assertIn("occupancy", route.metric_card.unknown_fields)

    def test_metric_card_is_compact_and_skill_cards_are_not_all_loaded(self):
        card = build_metric_card({
            "static": {"static_mmac_instructions": 0, "vgpr_per_thread": 31, "lds_bytes": 0},
            "timing": {"kernel_median_us": 10.0, "complete_call_median_us": 11.0},
            "dynamic": {"occupancy": "unknown", "dram_bytes": "unknown"},
        }, max_critical=3)
        self.assertLessEqual(len(card.critical_metrics), 3)
        self.assertEqual(len(list_skill_cards()), 7)
        self.assertEqual(get_skill_card("repair").allowed_axis, "repair_only")

    def test_context_contains_one_skill_and_shape_board(self):
        shape = describe_shape(
            task_key="reduce_sum_v1", shape_id="R04", dims=[128, 8192],
            dtype="float32", layout="row_major", stage="prefill",
        )
        context, route = build_routed_context(
            mode="diagnosis", descriptor=shape, profile={"static": {}, "timing": {}, "dynamic": {}},
            parent={"candidate_id": "a" * 64, "source_sha256": "b" * 64, "shape_scope": {"shape_id": "R04"}},
            hardware_card={"arch": "gfx936", "wavefront_size": 64}, task_contract={"task_key": "reduce_sum_v1"},
            shape_board=[{"shape_id": "R04", "regime_id": shape.regime_id, "candidate_id": "a" * 64, "status": "baseline"}],
        )
        self.assertEqual(context["schema_version"], "hip-single-agent-context-v1")
        self.assertEqual(len(context["skill_card"]["operator_families"]), 1)
        self.assertEqual(len(context["shape_board"]), 1)
        self.assertEqual(route.shape_id, "R04")

    def test_output_contracts_are_strict(self):
        diagnosis = parse_diagnosis({
            "target_shape": "R04", "regime": "aligned_vector_reduction",
            "bottleneck_hypothesis": "loads", "confidence": "geometric_prediction",
            "selected_axis": "memory_pipeline", "selected_skill": "reduce_sum_vectorization",
            "evidence_ids": ["shape.alignment.N_mod_8"], "unknown_fields": ["occupancy"],
        })
        self.assertEqual(diagnosis["target_shape"], "R04")
        strategy = parse_strategy({
            "target_shapes": ["R04"], "candidate_scope": "shape_specific",
            "mechanism": "vector_load", "selected_axis": "memory_pipeline",
            "source_regions": ["load_loop"], "expected_changes": ["vector ISA"],
            "falsification": ["no ISA change"], "fallback": "retain G0",
        })
        self.assertEqual(strategy["candidate_scope"], "shape_specific")


if __name__ == "__main__":
    unittest.main()

