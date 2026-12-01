import json,unittest,hashlib
from agent.generation_contract import source_bundle,source_text,ContractSourceAdvisor

class WholeFileTransportTests(unittest.TestCase):
 def test_opt_in_excludes_only_exact_whole_file_envelope(self):
  s='def build(n,*,block=256,threads=128):\n    return n+1\n'
  raw='\n\n```python\n'+s+'```'
  with self.assertRaises(SyntaxError):source_bundle(raw)
  body,receipt=source_text(raw,'whole_file_fence_v1')
  self.assertEqual(body,s)
  self.assertEqual(receipt['source_sha256'],hashlib.sha256(s.encode()).hexdigest())
  self.assertEqual(receipt['excluded_prefix']+body+receipt['excluded_suffix'],raw)
  self.assertEqual(receipt['source_bytes_added'],0)
  self.assertEqual(source_bundle(raw,transport='whole_file_fence_v1')['files'][0]['content'],s)
 def test_no_prose_suffix_missing_close_or_multiple_fence_salvage(self):
  s='def build(n,*,block=256,threads=128):\n    return n+1\n'
  raw='```python\n'+s+'```'
  for bad in ['discussion\n'+raw,raw+'explanation',raw[:-3],raw+'\n'+raw,'```python\ndef build(:\n```']:
   with self.assertRaises((ValueError,SyntaxError)):source_bundle(bad,transport='whole_file_fence_v1')
 def test_finish_length_still_rejected_and_receipt_is_returned_on_stop(self):
  c={'name':'unit','generation_transport':'whole_file_fence_v1'}
  advisor=ContractSourceAdvisor(c)
  src='def build(n,*,block=256,threads=128):\n    return n+1\n'
  raw={'model':'unit','id':'physical-receipt','choices':[{'finish_reason':'length','message':{'content':'```python\n'+src+'```'}}]}
  with self.assertRaises(ValueError):advisor.parse_response(json.dumps(raw).encode(),0)
  raw['choices'][0]['finish_reason']='stop'
  bundle,usage=advisor.parse_response(json.dumps(raw).encode(),0)
  self.assertEqual(bundle['files'][0]['content'],src)
  self.assertEqual(usage['source_transport']['envelope'],'one_whole_python_fence')

if __name__=='__main__':unittest.main()
