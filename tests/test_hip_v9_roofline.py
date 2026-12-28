import unittest

from optimization.hip_roofline import (
    compute_shape_roofline,
    compute_wave_efficiency,
    logical_flops,
    logical_io_bytes,
)


class RooflineTest(unittest.TestCase):
    def test_all_ten_tasks_have_positive_io_and_work(self):
        cases = {
            "add_relu_fp16_v1": (1003,), "silu_fp16_dev_v1": (1003,),
            "swiglu_fp16_v1": (16, 256), "reduce_sum_v1": (16, 256),
            "softmax_v1": (16, 256), "rmsnorm_v1": (16, 256),
            "layernorm_compat_v1": (16, 256), "residual_rmsnorm_v1": (16, 256),
            "matmul_v1": (64, 64, 64), "matmul_bias_silu_v1": (64, 64, 64),
        }
        for task, dims in cases.items():
            self.assertGreater(logical_io_bytes(task, dims), 0, task)
            self.assertGreater(logical_flops(task, dims), 0, task)

    def test_wave_quantisation(self):
        self.assertEqual(compute_wave_efficiency(128), {"grid_blocks": 128, "waves": 1.6, "tail_util": 0.6, "wave_eff": 0.8})
        self.assertEqual(compute_wave_efficiency(640)["wave_eff"], 1.0)

    def test_shape_metrics(self):
        row = compute_shape_roofline("add_relu_fp16_v1", (10000003,), 80.0, grid_blocks=128)
        self.assertEqual(row["bottleneck"], "memory")
        self.assertGreater(row["achieved_gbps"], 0)
        self.assertEqual(row["wave_eff"], 0.8)

    def test_missing_time_is_explicit(self):
        row = compute_shape_roofline("matmul_v1", (64, 64, 64), None)
        self.assertIsNone(row["achieved_tflops"])


if __name__ == "__main__":
    unittest.main()
