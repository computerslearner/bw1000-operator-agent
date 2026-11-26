import tempfile
import unittest
from pathlib import Path

import torch

from runner.compiler import build_shapes
from runner.weekly import inspect_output


class WeeklyCommonTests(unittest.TestCase):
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
