import unittest
class TargetedFeedback(unittest.TestCase):
 def test_scalar_reduce_arg_and_source_line(self):
  from agent.generation_feedback import api_hints
  src="def build():\n    T.reduce_sum(partial, out[bx,0], dim=0)\n"
  h=api_hints({'generated.py':src},"AttributeError: 'BufferLoad' object has no attribute 'shape'")
  self.assertTrue(any(x['line']==2 and x['argument']=='dst' for x in h))
 def test_layout_is_not_buffer_error(self):
  from agent.generation_feedback import api_hints
  h=api_hints({'x.py':'T.reduce_sum(row, acc, dim=0)'},'no available layout found')
  self.assertTrue(any(x['kind']=='reduction_layout' for x in h))
 def test_sblock_scope(self):
  from agent.generation_feedback import api_hints
  h=api_hints({'x.py':'T.sblock_attr({})'},'T.sblock_attr occurred outside of any T.sblock() frame')
  self.assertTrue(any(x['line']==1 and x['kind']=='sblock_scope' for x in h))
if __name__=='__main__':unittest.main()
