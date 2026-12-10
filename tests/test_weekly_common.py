import tempfile
import unittest
from pathlib import Path

import torch

from runner.compiler import build_shapes
from runner.weekly import inspect_output, make_timed_calls


class WeeklyCommonTests(unittest.TestCase):
    def test_relocated_manifest_uses_validated_file_in_runtime_report(self):
        import json
        import shutil
        from unittest.mock import patch
        from runner.weekly import development_inputs
        from runner.task_registry import get_task_adapter
        task = get_task_adapter("softmax_v1").task
        row = json.loads((task.directory / "cases.json").read_text())["lifecycle"]
        task_directory = task.directory
        with tempfile.TemporaryDirectory() as tmp, patch("runner.weekly.ROOT", Path(tmp)):
            shutil.copytree(task_directory, task.directory)
            _, _, first = development_inputs(task, [row])
            manifest_path = Path(first["manifest"])
            manifest = json.loads(manifest_path.read_bytes())
            case = manifest["cases"][row["case_id"]]
            case["file"] = "/unmounted/previous/location/input.pt"
            manifest_path.write_text(json.dumps(manifest))
            frozen = manifest_path.read_bytes()
            _, _, current = development_inputs(task, [row])
            self.assertEqual(first["cases"], current["cases"])
            self.assertTrue(Path(current["cases"][row["case_id"]]["file"]).is_file())
            self.assertEqual(frozen, manifest_path.read_bytes())

    def test_rounding_witness_distinguishes_semantics_within_provisional_tolerance(self):
        from runner.weekly import check_residual_rounding
        from tasks.residual_rmsnorm_v1.reference import reference
        correct = check_residual_rounding(reference,"cpu")
        def omitted(x,residual,gamma):
            value = x.float()+residual.float()
            return (value*torch.rsqrt(value.square().mean(-1,keepdim=True)+1e-5)*gamma.float()).half()
        wrong = check_residual_rounding(omitted,"cpu")
        self.assertTrue(correct["passed"])
        self.assertFalse(wrong["passed"])
        self.assertEqual(wrong["observed"],1.271484375)
        self.assertLess(abs(wrong["observed"]-correct["expected"]),0.001)

    def test_timed_calls_resolve_metadata_once_and_allocate_each_output(self):
        from types import SimpleNamespace
        queries=[]
        class Task:
            @property
            def reference(self):
                queries.append("resolve")
                return SimpleNamespace(reference=lambda x:x.sum(-1,keepdim=True))
            def output_shape(self,inputs):return (inputs[0].shape[0],1)
            def shape_key(self,row):return (row["M"],row["N"])
        x=torch.ones((3,33))
        def kernel(value,output):output.copy_(value.sum(-1,keepdim=True))
        reference,candidate=make_timed_calls(Task(),{(3,33):kernel},{"M":3,"N":33},(x,))
        self.assertEqual(queries,["resolve"])
        first=candidate()
        self.assertTrue(torch.equal(reference(),first))
        x.mul_(2)
        second=candidate()
        self.assertTrue(torch.equal(reference(),second))
        self.assertTrue(torch.equal(first,torch.full((3,1),33.)))
        self.assertNotEqual(first.untyped_storage().data_ptr(),second.untyped_storage().data_ptr())
        self.assertEqual(queries,["resolve"])

    def test_matrix_output_errors_report_linear_and_matrix_positions(self):
        x = torch.ones((3, 33))
        expected = x.sum(-1, keepdim=True)
        output = expected.clone()
        output[2, 0] += 1
        result = inspect_output((x,), (x.clone(),), output, expected, atol=1e-3, rtol=1e-5)
        self.assertEqual(result["status"], "numeric_fail")
        self.assertEqual(result["worst_index"], 2)
        self.assertEqual(result["worst_position"], [2, 0])
        self.assertEqual(result["bad_element_count"], 1)
        wrong_shape = inspect_output((x,), (x.clone(),), expected[:, 0], expected,
                                     atol=1e-3, rtol=1e-5)
        self.assertEqual(wrong_shape["status"], "interface_fail")
        self.assertEqual(wrong_shape["reason"], "shape")

    def test_compiler_preserves_both_axes_and_distinct_same_width_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "candidate.py"
            source.write_text('''
def build(m, n, *, block, threads):
    def kernel(x, y):
        return (m, n, block, threads)
    kernel.get_kernel_source = lambda: f"// shape {m} {n}"
    return kernel
''')
            kernels, records = build_shapes(source, [(128,4097), (1,4097), (128,4097)],
                                             {"block":256,"threads":128}, root / "generated")
            self.assertEqual(set(kernels), {(1,4097),(128,4097)})
            self.assertEqual(kernels[(128,4097)](None,None), (128,4097,256,128))
            self.assertEqual(len(records), 2)
            self.assertEqual(records[1]["shape"], [128,4097])
            self.assertNotEqual(records[0]["generated_source"], records[1]["generated_source"])


if __name__ == "__main__":
    unittest.main()
