import unittest
from agent.generation_abi_validation import kernel_only_guard

class OriginalCallableGuardTests(unittest.TestCase):
 def test_sdk_view_and_allocation_work_but_reference_arithmetic_is_blocked(self):
  import torch
  x=torch.tensor([1.,2.,3.])
  with kernel_only_guard():
   y=torch.as_strided(x,(2,),(1,))
   z=torch.empty_like(x)
   with self.assertRaisesRegex(ValueError,'aten.add'):
    torch.add(x,x)
   with self.assertRaisesRegex(ValueError,'aten.sum'):
    torch.sum(x)
  self.assertEqual(y.data_ptr(),x.data_ptr())
  self.assertEqual(y.tolist(),[1.,2.])
  self.assertEqual(z.shape,x.shape)

if __name__=='__main__':unittest.main()
