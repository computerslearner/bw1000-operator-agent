import json
import unittest

from optimization.hip_isa_pmc import analyze_gfx936_assembly

from optimization.hip_row_reduction import DOMAINS, make_row_sum, row_sum_description, validate_row_sum
from optimization.shape_registry import load_shape_spec, task_shapes
from scripts.run_qwen_generalization import HOLDOUT, SPEC, TASK, TRANSFER, failure_feedback, geometry


class RowReductionTest(unittest.TestCase):
    def setUp(self):
        self.params = {key: domain[0] for key, domain in DOMAINS.items()}

    def test_lds_resource_keeps_missing_and_measured_zero_distinct(self):
        self.assertIsNone(analyze_gfx936_assembly("s_endpgm", dynamic_lds_bytes=32)["lds_bytes"])
        zero = analyze_gfx936_assembly(".amdhsa_group_segment_fixed_size 0")
        self.assertEqual(zero["lds_bytes"], 0)
        observed = analyze_gfx936_assembly(".group_segment_fixed_size: 128", dynamic_lds_bytes=32)
        self.assertEqual(observed["lds_bytes"], 160)

    def test_zero_shuffle_compensation_retains_local_residuals(self):
        params = {**self.params, "local_compensation": True}
        kernel = make_row_sum("test_reduction", params)
        self.assertIn("local compensation residuals still sum linearly", str(row_sum_description()))
        self.assertIn("low += __shfl_xor(low", kernel.hip_source)
        self.assertIn("LEVELS = 0", kernel.hip_source)

    def test_cross_wave_reduction_requires_one_row(self):
        with self.assertRaisesRegex(ValueError, "one row"):
            validate_row_sum({**self.params, "wave_count": 2, "rows_per_block": 4})
        with self.assertRaises(ValueError):
            validate_row_sum({**self.params, "wave_count": True})
        with self.assertRaises(ValueError):
            validate_row_sum({key: value for key, value in self.params.items() if key != "load_width"})

    def test_last_block_and_source_are_geometry_independent(self):
        kernel = make_row_sum("test_reduction", {**self.params, "rows_per_block": 4, "load_width": 8})
        for rows, cols in ((17, 113), (257, 997)):
            launch = kernel.launch_spec.resolve_for_dims(("M", "N"), (rows, cols), 2)
            self.assertEqual(tuple(launch["grid"]), ((rows + 3)//4, 1, 1))
        self.assertEqual(kernel.launch_spec.block, (256, 1, 1))
        self.assertIn("HIP_DIM_N", kernel.hip_source)
        self.assertNotIn("shape_id", kernel.hip_source)

    def test_numeric_feedback_preserves_geometry_and_error_without_case_label(self):
        feedback = failure_feedback({
            "stage": "gate2_correctness", "resources": {"vgpr_count": 18},
            "reason": "testcase/uniform: bad=1 max_err=3.05e-05 (tol atol=1e-05, rtol=1e-06)",
        }, [{"shape_id": "testcase", "values": [31, 997]}])
        self.assertEqual(feedback["geometry"], [31, 997])
        self.assertEqual(feedback["bad_values"], 1)
        self.assertAlmostEqual(feedback["max_abs_error"], 3.05e-05)
        self.assertNotIn("testcase", json.dumps(feedback))

    def test_observations_ignore_shape_labels_order_and_transfer(self):
        a = [{"shape_id": "lone", "values": [19, 41]}, {"shape_id": "other", "values": [9, 41]}]
        measurements = {"shapes": {r["shape_id"]: {"candidate_us": 1, "pytorch_us": 2} for r in a}}
        b = [{**r, "shape_id": "new-" + r["shape_id"]} for r in reversed(a)]
        renamed = {"shapes": {"new-" + k:v for k,v in measurements["shapes"].items()}}
        obs = geometry(a, measurements)
        self.assertEqual(obs, geometry(b, renamed))
        self.assertNotIn("lone", json.dumps(obs))
        by_spec = lambda s: {tuple(r["values"]) for r in task_shapes(TASK, spec=load_shape_spec(s))}
        self.assertEqual(len(by_spec(TRANSFER)), 3)
        self.assertFalse(by_spec(TRANSFER) & (by_spec(SPEC) | by_spec(HOLDOUT)))


if __name__ == "__main__":
    unittest.main()
