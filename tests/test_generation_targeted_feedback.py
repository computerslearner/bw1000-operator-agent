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

class CompilerTransport(unittest.TestCase):
 def test_binary_package_is_removed_before_truncation_and_selection(self):
  from pathlib import Path
  from tempfile import TemporaryDirectory
  from agent.generation_feedback import compiler_messages,compiler_excerpt
  with TemporaryDirectory() as tmp:
   path=Path(tmp)/'process.log'
   path.write_text("Warning: Data race detected\nHCU_DEVICE_PACKAGE="+("ABCD"*1000)+"\n")
   self.assertEqual(compiler_excerpt(compiler_messages(path)),"Data race detected")
   path.write_text('HCU_DEVICE_PACKAGE={"error:":"ENCODED"}\n  File "/candidate/generated.py", line 72\nTypeError: invalid operand\n')
   excerpt=compiler_excerpt(compiler_messages(path))
   self.assertIn('line 72',excerpt)
   self.assertIn('TypeError: invalid operand',excerpt)
   self.assertNotIn('ENCODED',excerpt)
   path.write_text('HCU_DEVICE_PACKAGE=AAAABBBB')
   self.assertEqual(compiler_excerpt(compiler_messages(path)),"")

if __name__=='__main__':unittest.main()

class CompileProgressFeedback(unittest.TestCase):
 def test_timeout_identifies_only_the_open_shape(self):
  from optimization.compile_progress import summarize
  import json
  shapes=["a","b"]
  events=[{"key":"a","phase":"start"},{"key":"a","phase":"done","seconds":1.2},{"key":"b","phase":"start"}]
  def trace(items):
   return "\n".join("HCU_COMPILE_CASE="+json.dumps(r) for r in items)
  result=summarize(trace(events),shapes)
  self.assertEqual(result,{"completed":[{"key":"a","seconds":1.2}],"active":"b","total":2})
  for bad in (events[1:], events+[events[-1]], events+[{"key":"b","phase":"done","seconds":float("nan")}], []):
   self.assertIsNone(summarize(trace(bad),shapes))
