import unittest
from optimization.open_projection import validate_patch, break_even

class OpenProjectionTests(unittest.TestCase):
 def test_patch_only_allowed_source(self):
  validate_patch({"implementation.py":b"x"},{"implementation.py":b"y"})
  with self.assertRaises(ValueError):validate_patch({"implementation.py":b"x"},{"implementation.py":b"y","reference.py":b"z"})
 def test_forbid_host_access_and_caching(self):
  for source in [b"import os\n",b"import ctypes\n",b"import torch\ncache={}\n",b"import torch\nx=torch.load('secret')\n"]:
   with self.assertRaises(ValueError):validate_patch({"implementation.py":b""},{"implementation.py":source})
 def test_break_even_counts_preparation(self):
  self.assertEqual(break_even(100,20,40),6)
  self.assertIsNone(break_even(100,50,40))

 def test_prepared_weight_invalidation_and_explicit_replacement(self):
  import torch
  from optimization.projection_worker import PreparedWeight
  source=torch.tensor([1.,2.],dtype=torch.float16)
  prepared=PreparedWeight(source)
  self.assertTrue(torch.equal(prepared.get(),source.float()))
  source.add_(1)
  with self.assertRaises(ValueError):prepared.get()
  fresh=PreparedWeight(source.clone())
  self.assertTrue(torch.equal(fresh.get(),source.float()))

 def test_container_roots_cover_every_frozen_source(self):
  from optimization.open_projection import container_roots
  roots=container_roots({'source_hashes':{'agent/source_workflow.py':'hash','runner/compiler.py':'hash'}})
  self.assertIn('agent',roots)
  self.assertIn('runner',roots)
