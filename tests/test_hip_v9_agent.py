import unittest

from agent.hip_skeleton_agent import build_judge_payload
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


if __name__ == "__main__":
    unittest.main()
