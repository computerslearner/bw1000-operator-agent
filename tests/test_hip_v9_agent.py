import unittest

from agent.hip_skeleton_agent import build_judge_payload
from optimization.hip_gfx936_library import describe_skeleton_for_task, instantiate_skeleton
from optimization.hip_multishape import HIP_SHAPE_ABI_HEADER
from optimization.hip_multishape import partition_task_shapes
from optimization.shape_registry import load_shape_spec
from optimization.hip_v7_preflight import check_static_bounds_hazards


class V9AgentRooflineTest(unittest.TestCase):
    def _inputs(self):
        grouped = {"wide": [{"shape_id": "L01", "values": [512, 512]}]}
        state = {"wide": {"promoted_count": 0, "shape_timings": {"L01": {"g0_median_us": 80.0, "grid_blocks": 127}}, "isa": {"isa_flags": []}, "pmc": {}}}
        return grouped, state

    def test_roofline_full_arm_and_zero_leakage(self):
        grouped, state = self._inputs()
        full = build_judge_payload(arm="full_isa_pmc", task_key="layernorm_compat_v1", round_idx=1, max_rounds=6, grouped_shapes=grouped, regime_state=state, history=[])
        wall = build_judge_payload(arm="wall_only", task_key="layernorm_compat_v1", round_idx=1, max_rounds=6, grouped_shapes=grouped, regime_state=state, history=[])
        blind = build_judge_payload(arm="blind_hip", task_key="layernorm_compat_v1", round_idx=1, max_rounds=6, grouped_shapes=grouped, regime_state=state, history=[])
        row = full["regimes"][0]
        self.assertIn("roofline", row)
        self.assertIn("optimization_headroom", row)
        self.assertIn("wave_quantization:low_tail_util", row["optimization_headroom"]["reasons"])
        self.assertNotIn("roofline", wall["regimes"][0])
        self.assertNotIn("roofline", blind["regimes"][0])

    def test_static_bounds_checker_is_conservative(self):
        safe = "uint4* p; int idx=0; if (idx < n_vec) out[idx] = p[idx];"
        self.assertEqual(check_static_bounds_hazards(safe)["errors"], [])
        bad = "uint4* row_ptr; auto* q = reinterpret_cast<uint4*>(row_ptr); q[0] = q[1];"
        self.assertTrue(check_static_bounds_hazards(bad)["errors"])

    def test_v9_controlled_knobs_round_trip(self):
        k = instantiate_skeleton("silu_fp16_dev_v1", "silu_v9", {"math_mode": "exp2f_fast", "stream_mode": "nt_u4"})
        self.assertEqual(k.knobs["math_mode"], "exp2f_fast")
        self.assertEqual(k.knobs["stream_mode"], "nt_u4")
        self.assertIn("hlk_fast_exp2f", HIP_SHAPE_ABI_HEADER)

    def test_track_b_extended_catalog_is_explicit_and_splitk_aware(self):
        spec = describe_skeleton_for_task("matmul_v1", extended_catalog=True)
        self.assertIn("kmaj_f32_mmac", spec["allowed_knobs"]["precision"])
        self.assertEqual(spec["allowed_knobs"]["split_k"], [1, 2, 3, 4, 5])
        k = instantiate_skeleton("matmul_v1", "kmaj", {"precision": "kmaj_f32_mmac", "split_k": 3, "bm": 128, "bn": 128, "wm": 4, "wn": 4}, extended_catalog=True)
        self.assertEqual(k.knobs["split_k"], 3)
        self.assertEqual(k.knobs["layout"], "kmaj_half_lds")

    def test_layernorm_tall_narrow_is_partitioned_and_available(self):
        spec = load_shape_spec("configs/thesis_dev_v2_shapes.json")
        task = next(item for item in spec["tasks"] if item["task_key"] == "layernorm_compat_v1")
        grouped = partition_task_shapes(task["task_key"], task["shapes"])
        self.assertIn("tall_narrow", grouped)
        self.assertEqual({row["shape_id"] for row in grouped["tall_narrow"]}, {"M03", "L03"})


if __name__ == "__main__":
    unittest.main()
