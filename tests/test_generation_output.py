import unittest,json
from analysis.generation_output import classify_reply
GOOD='import torch\n\ndef build(n,*,block=256,threads=128):\n    return n+1\n# END_GENERATED_MODULE\n'
def raw(text,finish='stop'):return {'choices':[{'finish_reason':finish,'message':{'content':text,'reasoning':'not included in classifier output'}}],'usage':{'completion_tokens':100,'completion_tokens_details':{'reasoning_tokens':10}}}
class OutputClassifier(unittest.TestCase):
 def test_complete_requires_ast_build_marker_and_stop(self):
  a=classify_reply(raw(GOOD));self.assertTrue(a['strict_complete_module']);self.assertEqual(a['first_python_statement_offset'],0)
  b=classify_reply(raw(GOOD,'length'));self.assertTrue(b['structural_complete_module']);self.assertFalse(b['strict_complete_module']);self.assertTrue(b['truncation_observed'])
 def test_unknown_is_not_truncation(self):
  a=classify_reply(None);self.assertTrue(a['unknown']);self.assertFalse(a['truncation_observed']);self.assertIsNone(a['first_python_statement_offset'])
 def test_prose_and_quoted_keywords_are_not_module(self):
  a=classify_reply(raw('We should use "import torch" and later def build.'));self.assertFalse(a['strict_complete_module']);self.assertIsNone(a['first_python_statement_offset'])
 def test_no_salvage_of_good_suffix(self):
  prefix='Explanation before source.\n';a=classify_reply(raw(prefix+GOOD));self.assertFalse(a['strict_complete_module']);self.assertEqual(a['first_complete_module_offset'],len(prefix))
 def test_bad_source_after_valid_import_not_complete(self):
  a=classify_reply(raw('import torch\ndef build(:\n# END_GENERATED_MODULE'));self.assertEqual(a['first_python_statement_offset'],0);self.assertFalse(a['structural_complete_module'])
 def test_single_fence_and_docstring(self):
  text='"""metadata"""\n'+GOOD;a=classify_reply(raw('```python\n'+text+'```'));self.assertTrue(a['strict_complete_module']);self.assertEqual(a['first_python_statement_offset'],10)
 def test_string_interior_import_does_not_count(self):
  text='"""\nimport torch\n"""\nExplanation text.';a=classify_reply(raw(text));self.assertIsNone(a['first_python_statement_offset']);self.assertFalse(a['strict_complete_module'])
 def test_json_lines_is_separate_decoded_domain(self):
  a=classify_reply(raw(json.dumps({'source_lines':GOOD.splitlines()})),mode='source_lines_json');self.assertTrue(a['strict_complete_module']);self.assertEqual(a['offset_domain'],'decoded_source')
if __name__=='__main__':unittest.main()
