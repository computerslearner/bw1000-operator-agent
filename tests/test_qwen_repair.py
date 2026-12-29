import unittest
from types import SimpleNamespace

from scripts.run_qwen_repair import (
    SYMBOL, input_guard, payload, recurring, trial_order, agent,
)


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"shape_id": "L04", "values": [2048, 8192]}]
        self.abi = SimpleNamespace(axes=["M", "N"], args=[], numeric_profile="test", precision_rules=[])
        self.failure = dict(failed_stage="gate2_correctness", diagnostic="L04/uniform: bad=1 max_err=1e-5")

    def test_matching_failure_only(self):
        self.assertFalse(recurring([self.failure]))
        self.assertFalse(recurring([self.failure, dict(self.failure, diagnostic="other")]))
        self.assertFalse(recurring([self.failure, dict(self.failure, failed_stage="gate1_compile")]))
        args = (self.abi, self.rows, "source", [self.failure, self.failure])
        a = payload(*args, "standard")
        b = payload(*args, "mechanism")
        self.assertIn("TwoSum", b.pop("repair_hint"))
        self.assertEqual(a, b)

    def test_invalid_writer_mapping_and_precision(self):
        def guard(y, src):
            variant, _ = agent.materialize_generated_c0(required_symbol=SYMBOL, response={
                "hip_source": src, "grid_x_expr": "HIP_DIM_M", "grid_y_expr": y})
            return input_guard(variant, self.rows, SimpleNamespace(axes=self.abi.axes, args=["x", "out"]))
        self.assertIn("1D", guard("ceildiv(N, 1)", "float x;"))
        self.assertIn("FP32", guard("1", "double x;"))
        self.assertEqual(guard("1", "float x; // double"), "")

    def test_order_and_budget(self):
        self.assertEqual(list(trial_order()), [
            (3101, "standard"), (3101, "mechanism"), (3102, "mechanism"),
            (3102, "standard"), (3103, "standard"), (3103, "mechanism")])
