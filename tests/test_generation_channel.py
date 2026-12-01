import copy,unittest
from agent import generation
from agent.model_backends import get_backend
class ChannelControl(unittest.TestCase):
 def test_guided_changes_only_structured_final_prefix(self):
  config=generation.read(generation.CONFIG)['model'];a=get_backend(config).request(config,'same system',{'task':'same'},None)
  bconfig={**config,'generation_channel_control':'guided_regex_v1'};b=get_backend(bconfig).request(bconfig,'same system',{'task':'same'},None)
  extra=b.pop('structured_outputs');self.assertEqual(a,b);self.assertEqual(extra,{'regex':'import torch\n'+r'[\s\S]*'})
  self.assertTrue(b['chat_template_kwargs']['enable_thinking']);self.assertEqual(b['thinking_token_budget'],4096)
 def test_normal_default_has_no_control(self):
  config=generation.read(generation.CONFIG)['model'];self.assertNotIn('generation_channel_control',config);self.assertFalse(config.get('generation_check_only',False))
 def test_guided_rejects_silent_thinking_off_or_other_output(self):
  config={**generation.read(generation.CONFIG)['model'],'generation_channel_control':'guided_regex_v1','enable_thinking':False};config.pop('thinking_token_budget')
  with self.assertRaises(ValueError):get_backend(config).request(config,'x',{},None)
  config.update(enable_thinking=True,generation_output='module_json')
  with self.assertRaises(ValueError):get_backend(config).request(config,'x',{},None)
 def test_guided_rejects_other_api_and_unknown_control(self):
  config={**generation.read(generation.CONFIG)['model'],'generation_channel_control':'guided_regex_v1','api':'responses'}
  with self.assertRaises(ValueError):get_backend(config)
  config.update(api='chat_completions',generation_channel_control='typo')
  with self.assertRaises(ValueError):get_backend(config).request(config,'x',{},None)
if __name__=='__main__':unittest.main()
