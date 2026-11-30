import unittest
from optimization.matrix_patch_study import validate_model_patch
class MatrixPatchTests(unittest.TestCase):
 def test_exact_trusted_library_import_allowed(self):
  validate_model_patch({'implementation.py':b'import torch\n'},{'implementation.py':b'from runner.matrix_library import fp16_fp32\nimport torch\n'})
 def test_arbitrary_runner_import_rejected(self):
  with self.assertRaises(ValueError):validate_model_patch({'implementation.py':b'import torch\n'},{'implementation.py':b'from runner.process import save\n'})
 def test_library_rejects_cpu_before_loading(self):
  import torch
  from runner.matrix_library import fp16_fp32
  with self.assertRaises(ValueError):fp16_fp32(torch.ones(2,2).half(),torch.ones(2,2).half())
