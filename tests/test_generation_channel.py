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
 def test_v6_guides_source_and_keeps_local_edit_schema(self):
  from agent.generation_contract import ContractSourceAdvisor,LocalEditAdvisor
  config=generation.read(generation.ROOT/"configs/source_generation_projection_release.json")["model"]
  config={**config,"generation_channel_control":"guided_regex_v1"}
  from unittest.mock import patch
  with patch("agent.first_draft.first_request_payload",side_effect=lambda payload,strategy:payload):
   request=ContractSourceAdvisor(config).request_data({})
  self.assertEqual(request["structured_outputs"],{"regex":"import torch\n"+r"[\s\S]*"})
  source="def build(*args, **kwargs):\n    return 1\n"
  edit=LocalEditAdvisor(config,source).request_data({"parent_source":source})
  self.assertNotIn("structured_outputs",edit)
  self.assertIn("response_format",edit)
  self.assertTrue(edit["chat_template_kwargs"]["enable_thinking"])
  older={**config,"generation_policy":"complete_module_v3"}
  with self.assertRaises(ValueError):
   get_backend(older).request(older,"x",{},{"type":"object"})

if __name__=='__main__':unittest.main()


class BoundedSourceChannel(unittest.TestCase):
 def config(self):
  return dict(generation.read(generation.ROOT/"configs/source_generation_projection_bounds.json")["model"],generation_channel_control="bounded_python_v1")
 def test_budget_and_exact_model_bytes(self):
  import hashlib
  from agent.generation_source_channel import specification,validate
  text="import torch\ndef build(n,block=256,threads=128):\n    return n\n# END_GENERATED_MODULE\n"
  cfg=self.config();receipt=validate(text,cfg)
  self.assertEqual(receipt["source_sha256"],hashlib.sha256(text.encode()).hexdigest())
  self.assertEqual(receipt["source_bytes_added"],0)
  for quota in (1024,4096,12288):
   self.assertLessEqual(specification(dict(cfg,source_output_tokens=quota))["max_source_bytes"]+1,quota)
 def test_rejects_prose_unicode_and_extra_lines(self):
  from agent.generation_source_channel import specification,validate,HEADER,FOOTER
  cfg=self.config()
  for text in ("Explanation\n"+HEADER+FOOTER,HEADER+"# notes\n"+FOOTER,
               HEADER+"x='解释'\n"+FOOTER,HEADER+"x="+"a"*200+"\n"+FOOTER,
               HEADER+"pass\n"*(specification(cfg)["max_body_lines"]+1)+FOOTER):
   with self.assertRaises(ValueError):validate(text,cfg)
 def test_source_receipt_and_json_edit_are_separate_protocols(self):
  import json
  from agent.generation_contract import ContractSourceAdvisor,LocalEditAdvisor
  cfg=self.config();source="import torch\ndef build(n,block=256,threads=128):\n    return n\n# END_GENERATED_MODULE\n"
  raw=json.dumps({"model":cfg["name"],"choices":[{"finish_reason":"stop","message":{"content":source}}],"usage":{"total_tokens":10}}).encode()
  bundle,usage=ContractSourceAdvisor(cfg).parse_response(raw,100)
  self.assertEqual(bundle["files"][0]["content"],source)
  self.assertEqual(usage["source_channel"]["source_bytes_added"],0)
  edit=LocalEditAdvisor(cfg,source).request_data({})
  self.assertNotIn("structured_outputs",edit)
  self.assertIn("response_format",edit)
  with self.assertRaises(ValueError):ContractSourceAdvisor(dict(cfg,generation_transport="projection_source_sections_v1"))

 def test_v2_keeps_a_complete_conditional_tuple_assignment(self):
  from agent.generation_source_channel import validate,specification
  cfg=self.config()
  source=("import torch\ndef build(n,block=256,threads=128):\n"
          "    groups, depth = _groups_depth(N) if long else (1, K)\n"
          "    return n\n# END_GENERATED_MODULE\n")
  with self.assertRaises(ValueError):validate(source,cfg)
  newer=dict(cfg,generation_channel_control="bounded_python_v2")
  self.assertEqual(validate(source,newer)["source_bytes_added"],0)
  self.assertLessEqual(specification(newer)["max_source_bytes"]+1,newer["source_output_tokens"])

 def test_v3_preserves_long_expressions_and_unrestricted_continuations(self):
  import ast
  from agent.generation_source_channel import validate,specification
  cfg=dict(self.config(),generation_channel_control="bounded_python_v3")
  source=("import torch\ndef build(n,block=256,threads=128):\n"
          "    state = (n + threads + block + 123456789 + 987654321 + 123456789 + 987654321 + 123456789)\n"
          "    value = max(\n        state\n        , n\n    )\n"
          + "    value += 1\n"*110
          + "    return value\n# END_GENERATED_MODULE\n")
  ast.parse(source)
  self.assertEqual(validate(source,cfg)["source_bytes_added"],0)
  limits=specification(cfg)
  self.assertIsNone(limits["max_body_lines"])
  self.assertLessEqual(limits["max_source_bytes"]+1,cfg["source_output_tokens"])
  with self.assertRaises(ValueError):validate(source+"pass\n",cfg)
  with self.assertRaises(ValueError):validate("import torch\n"+"x"*13000+"\n# END_GENERATED_MODULE",cfg)
