import math, struct, unittest
from analysis.projection_precision import half_units, round_bits, exact_dot
from kernels.hcu.projection_dispatch_fp16 import route

class PrecisionOracle(unittest.TestCase):
 def test_half_dyadic(self):
  for x in [0.,-0.,1.,-.5,2**-24,65504.]:
   bits=int.from_bytes(struct.pack('<e',x),'little')
   self.assertEqual(half_units(bits)*2**-24,x)
 def test_even_midpoint(self):
  # Values are exact integer units of 2^-48.
  self.assertEqual(round_bits(int(1.00048828125*2**48),48,16),0x3c00)
  self.assertEqual(round_bits(int(1.00146484375*2**48),48,16),0x3c02)
  self.assertEqual(round_bits(1,25,16),0)
  self.assertEqual(round_bits(3,25,16),2)
 def test_float32_round_and_cancellation(self):
  self.assertEqual(round_bits(2**24+1,24,32),0x3f800000)
  a=[0x3c00,0x3c00,0xbc00];b=[0x6800,0x2c00,0x6800]
  x=exact_dot(a,b)
  self.assertEqual(x['exact_scaled_integer'],str(2**44))
  self.assertEqual(x['rounded_FP16_bits'],0x2c00)
 def test_dispatch_domain(self):
  self.assertEqual(route(1,18944,3584),'half_output')
  self.assertEqual(route(128,18944,3584),'fp32_epilogue')
  self.assertEqual(route(32,18944,3584),'fp32_epilogue')
  self.assertEqual(route(1,17,3584),'fp32_epilogue')
class HalfNeighbors(unittest.TestCase):
 def test_adjacent_values_without_half_nextafter(self):
  import torch
  from optimization.projection_precision_study import half_neighbors
  x=torch.tensor([0.,-0.,1.,-1.,2**-24,-2**-24],dtype=torch.float16)
  lower,upper=half_neighbors(x)
  self.assertEqual(lower.tolist(),[-2**-24,-2**-24,1-2**-11,-1-2**-10,0.,-2*2**-24])
  self.assertEqual(upper.tolist(),[2**-24,2**-24,1+2**-10,-1+2**-11,2*2**-24,-0.])
if __name__=='__main__':unittest.main()

