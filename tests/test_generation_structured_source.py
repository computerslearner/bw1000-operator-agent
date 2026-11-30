import ast,json,unittest
from pathlib import Path
from agent.generation import generation_advisor
from agent.model_backends import ChatCompletionsBackend
class StructuredSource(unittest.TestCase):
 def config(self):
  return {'name':'fixture','temperature':.2,'max_tokens':16384,'source_output_tokens':12288,
   'enable_thinking':True,'thinking_token_budget':4096,'generation_output':'module_json',
   'generation_policy':'complete_module_v4_json'}
 def test_json_source_preserves_code_and_thinking_enabled(self):
  advisor=generation_advisor(self.config());request=advisor.request_data({})
  self.assertEqual(request['response_format']['type'],'json_schema')
  self.assertTrue(request['chat_template_kwargs']['enable_thinking'])
  code='def build(n, *, block=256, threads=128):\n    return n\n# END_GENERATED_MODULE\n'
  def parse(data,finish='stop'):
   raw={'model':'fixture','choices':[{'finish_reason':finish,'message':{'reasoning':'separate thought','content':json.dumps(data)}}]}
   return advisor.parse_response(json.dumps(raw).encode(),10)
  response,_=parse({'source':code});self.assertEqual(response['files'][0]['content'],code)
  for bad in [{'source':code,'extra':'no'}, {'source':code.replace('# END_GENERATED_MODULE','')},{'source':'def build('}]:
   with self.assertRaises((ValueError,SyntaxError)):parse(bad)
  with self.assertRaises(ValueError):parse({'source':code},'length')
 def test_published_macro_has_real_newline_when_python_evaluates_literal(self):
  text=(Path(__file__).resolve().parents[1]/'docs/hcu_generation_api.md').read_text()
  line=next(x for x in text.splitlines() if 'T.import_source(' in x)
  expr=line[line.index('T.import_source('):].split(') was independently')[0]+')'
  value=ast.parse(expr,mode='eval').body.args[0].value
  self.assertTrue(value.endswith('\n'))
  self.assertNotIn('\\n',value)
if __name__=='__main__':unittest.main()
