import json,unittest
from agent.generation import generation_advisor,context
from agent.model_backends import ChatCompletionsBackend
from agent.python_module import python_bundle
from runner.task_registry import get_task_adapter

class ReliabilityProtocol(unittest.TestCase):
 def config(self):
  return {'name':'fixture','temperature':.2,'max_tokens':12288,'source_output_tokens':12288,
   'enable_thinking':False,'generation_output':'python_module','generation_policy':'complete_module_v3'}
 def test_v3_requires_eof_without_repairing_model_source(self):
  advisor=generation_advisor(self.config());code='def build(n, *, block=256, threads=128):\n    return n\n'
  def parse(text,reason='stop'):
   return advisor.parse_response(json.dumps({'model':'fixture','choices':[{'finish_reason':reason,'message':{'content':text}}]}).encode(),10)
  with self.assertRaisesRegex(ValueError,'END_GENERATED_MODULE'):parse(code)
  parsed,_=parse(code+'# END_GENERATED_MODULE\n')
  self.assertEqual(parsed['files'][0]['content'],code+'# END_GENERATED_MODULE\n')
  with self.assertRaises(ValueError):parse(code+'# END_GENERATED_MODULE\n','length')
  # Old plain module protocol keeps its original acceptance rules.
  self.assertEqual(python_bundle(code)['files'][0]['content'],code)
 def test_source_quota_must_have_room_outside_reasoning(self):
  config=self.config();request=ChatCompletionsBackend().request(config,'source',{},None)
  self.assertFalse(request['chat_template_kwargs']['enable_thinking'])
  config.update(enable_thinking=True,thinking_token_budget=2048)
  with self.assertRaisesRegex(ValueError,'source output'):ChatCompletionsBackend().request(config,'source',{},None)
 def test_contract_context_has_supported_api_but_no_target_source(self):
  adapter=get_task_adapter('matmul_v1');prompt=context(adapter,include_contract=True,policy='complete_module_v3')
  self.assertIn('platform_api',prompt);self.assertIn('complete_module_v3',str(prompt))
  self.assertNotIn((__import__('agent.generation',fromlist=['ROOT']).ROOT/adapter.default_source).read_text(),json.dumps(prompt))
 def test_failure_classification_keeps_truncation_and_compile_distinct(self):
  from agent.generation_feedback import classify
  self.assertEqual(classify('generate',{'choices':[{'finish_reason':'length'}]},None),'truncation')
  self.assertEqual(classify('register',{},'SyntaxError: invalid syntax'),'syntax')
  self.assertEqual(classify('evaluate',{},'container failed compile'),'compile_or_execution')
 def test_legacy_request_remains_available(self):
  cfg={'name':'fixture','temperature':.7,'max_tokens':8192,'enable_thinking':True,'thinking_token_budget':2048,'generation_output':'python_module'}
  req=generation_advisor(cfg).request_data({'fixture':True})
  self.assertTrue(req['chat_template_kwargs']['enable_thinking']);self.assertEqual(req['thinking_token_budget'],2048)
  code='def build(n):\n    return n\n'
  parsed,_=generation_advisor(cfg).parse_response(json.dumps({'model':'fixture','choices':[{'finish_reason':'stop','message':{'content':code}}]}).encode(),10)
  self.assertEqual(parsed['files'][0]['content'],code)
if __name__=='__main__':unittest.main()
