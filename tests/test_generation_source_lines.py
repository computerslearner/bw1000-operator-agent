import json,unittest
from agent.generation import generation_advisor
class SourceLineTransport(unittest.TestCase):
 def test_each_returned_line_is_preserved_without_synthesizing_code(self):
  cfg={'name':'fixture','temperature':.2,'max_tokens':16384,'source_output_tokens':12288,'enable_thinking':True,
   'thinking_token_budget':4096,'generation_output':'source_lines_json','generation_policy':'complete_module_v5_lines'}
  advisor=generation_advisor(cfg)
  self.assertTrue(advisor.request_data({})['chat_template_kwargs']['enable_thinking'])
  lines=['','import tilelang','','def build(n, *, block=256, threads=128):','    return n','# END_GENERATED_MODULE']
  def reply(data):
   return advisor.parse_response(json.dumps({'model':'fixture','choices':[{'finish_reason':'stop','message':{'content':json.dumps(data)}}]}).encode(),1)
  result,_=reply({'source_lines':lines})
  self.assertEqual(result['files'][0]['content'],'\n'.join(lines)+'\n')
  for bad in [{'source_lines':['# END_GENERATED_MODULE']},{'source_lines':lines+['trailing prose']},
              {'source_lines':['def build(n):\n    return n','# END_GENERATED_MODULE','']},
              {'source_lines':[1,2,3]},{'source_lines':lines,'source':'mixed'}]:
   with self.assertRaises((ValueError,SyntaxError)):reply(bad)
if __name__=='__main__':unittest.main()
