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

 def test_exact_import_inside_try_preserves_valid_syntax(self):
  source=b'import torch\ndef f(a,b):\n try:\n  from runner.matrix_library import fp16_fp32\n except Exception:\n  return None\n return fp16_fp32(a,b)\n'
  validate_model_patch({'implementation.py':b'import torch\n'}, {'implementation.py':source})
