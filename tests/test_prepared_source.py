"""Source identity and complete-call boundaries for the public prepared API."""
import unittest
from unittest.mock import patch

from optimization.prepared_source import validate_package, bind_graph


class PreparedSourceTests(unittest.TestCase):
    def test_manifest_mismatch_is_rejected_before_launch(self):
        with self.assertRaisesRegex(ValueError, "manifest"):
            validate_package({"manifest": "changed", "plan": {}}, "frozen", {})

    def test_plan_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "plan"):
            validate_package({"manifest": "frozen", "plan": {"threads": 64}},
                             "frozen", {"threads": 128})

    def test_bound_call_allocates_fresh_output_and_observes_updates(self):
        import torch
        x = torch.tensor([2., 3.])
        calls = []
        def kernel(a, out):
            calls.append(out.data_ptr())
            out.copy_(a * 2)
        row = {"io": [[[2], "float32"], [[2], "float32"]], "graph": {}}
        with patch("runner.device_package.LaunchGraph", return_value=kernel), \
             patch("runner.device_package.prepare_launch", side_effect=lambda x: x):
            fn = bind_graph(row, (x,))
            first = fn()
            x.add_(1)
            second = fn()
        self.assertTrue(torch.equal(first, torch.tensor([4., 6.])))
        self.assertTrue(torch.equal(second, torch.tensor([6., 8.])))
        self.assertNotEqual(calls[0], calls[1])

    def test_incompatible_dtype_rejected(self):
        import torch
        row = {"io": [[[2], "float16"], [[2], "float16"]], "graph": {}}
        with self.assertRaisesRegex(ValueError, "inputs"):
            bind_graph(row, (torch.ones(2),))

    def test_grad_inputs_rejected(self):
        import torch
        row = {"io": [[[2], "float32"], [[2], "float32"]], "graph": {}}
        with self.assertRaisesRegex(ValueError, "inference"):
            bind_graph(row, (torch.ones(2, requires_grad=True),))


if __name__ == "__main__":
    unittest.main()
