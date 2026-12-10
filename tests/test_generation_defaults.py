import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from agent import generation
from runner.process import save
from runner.observation import digest

TASKS=('add_relu_fp16_v1','reduce_sum_v1','softmax_v1','rmsnorm_v1','matmul_v1','residual_rmsnorm_v1','matmul_bias_silu_v1','layernorm_compat_v1')

class GenerationDefaultTests(unittest.TestCase):
 def test_bare_eight_model_prepares_use_contract_without_dispatch_or_examples(self):
  with tempfile.TemporaryDirectory() as tmp,patch.object(generation,'RUNS',Path(tmp)),patch('agent.model_backends.ChatCompletionsBackend.dispatch',side_effect=AssertionError('no model request')):
   for task in TASKS:
    expected=generation.ROOT/'configs'/{'matmul_bias_silu_v1':'source_generation_projection_flexible.json','layernorm_compat_v1':'source_generation_layernorm_v3.json','residual_rmsnorm_v1':'source_generation_residual_rounding.json'}.get(task,'source_generation_contract.json')
    state=generation.prepare(task);folder=Path(tmp)/state['id'];q=json.loads((folder/'prepared_request.json').read_bytes());payload=json.loads(q['messages'][-1]['content'])
    call="build("+", ".join(payload["shape_axes"])+f", block={payload['plan']['block']}, threads={payload['plan']['threads']})"
    self.assertIn(call,payload["platform_api"]["text"])
    self.assertEqual(state['config']['path'],str(expected));self.assertEqual(state['model_calls'],0)
    self.assertEqual(state['config']['sha256'],digest(expected));self.assertEqual(payload['generation_policy'],'contract_source_v6')
    self.assertFalse(any(k in payload for k in ('example','example_path','example_sha256')));self.assertTrue(q['chat_template_kwargs']['enable_thinking'])
 def test_layernorm_explicit_profile_remains_bound(self):
  from agent.generation_evidence import validation_profile
  with tempfile.TemporaryDirectory() as tmp,patch.object(generation,'RUNS',Path(tmp)):
   default=generation.prepare('layernorm_compat_v1')
   old=generation.prepare('layernorm_compat_v1',config_path=generation.CONTRACT_CONFIG)
   self.assertEqual(validation_profile(default),'contract_boundaries_v3')
   self.assertEqual(validation_profile(old),'contract_boundaries_v2')
 def test_fresh_residual_uses_public_rounding_profile(self):
  from agent.generation_evidence import validation_profile
  with tempfile.TemporaryDirectory() as tmp,patch.object(generation,'RUNS',Path(tmp)):
   state=generation.prepare('residual_rmsnorm_v1')
   self.assertEqual(validation_profile(state),'residual_rounding_v1')
   legacy=generation.prepare('residual_rmsnorm_v1',config_path=generation.CONTRACT_CONFIG)
   self.assertEqual(validation_profile(legacy),'contract_boundaries_v2')
 def test_explicit_legacy_and_replay_keep_historical_configuration(self):
  with tempfile.TemporaryDirectory() as tmp,patch.object(generation,'RUNS',Path(tmp)):
   for kwargs in ({'config_path':generation.CONFIG},{'replay':{}}):
    state=generation.prepare('softmax_v1',**kwargs);prompt=json.loads((Path(tmp)/state['id']/'prompt.json').read_bytes())
    self.assertEqual(state['config']['path'],str(generation.CONFIG));self.assertIn('example',prompt)
 def test_project_mode_routes_only_new_models_to_contract(self):
  from agent import workflow_steps as steps
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);replay=root/'replay.json';save(replay,{'entry':'x.py','files':[]});rid=generation.report_run_id()
   for mode in ('model','registered','replay'):
    state={'id':rid,'status':'provisional_pass','model_calls':0,'candidate':'a'*64};work=root/mode;work.mkdir();inputs={'task':'softmax_v1','mode':mode,'replay':{'path':str(replay),'sha256':digest(replay)}}
    with patch.object(generation,'prepare',return_value=state) as prepare,patch.object(generation,'resume',return_value=state),patch.object(generation,'complete_evaluation',return_value={'path':'timed','sha256':'b'*64}):steps.generate(inputs,work)
    expected=generation.ROOT/('configs/source_generation_contract.json' if mode=='model' else 'configs/source_generation.json')
    self.assertEqual(prepare.call_args.kwargs['config_path'],expected)

 def test_existing_project_binding_keeps_its_bound_configuration(self):
  from agent import workflow_steps as steps
  with tempfile.TemporaryDirectory() as tmp:
   work=Path(tmp);state={'id':generation.report_run_id(),'status':'provisional_pass','model_calls':1,'candidate':'a'*64,'config':{'path':str(generation.CONFIG),'sha256':digest(generation.CONFIG)}};save(work/'generation.json',state)
   with patch.object(generation,'prepare',side_effect=AssertionError('old binding was replaced')),patch.object(generation,'resume',return_value=state),patch.object(generation,'complete_evaluation',return_value={'path':'timed','sha256':'b'*64}):steps.generate({'task':'softmax_v1','mode':'model'},work)
   self.assertEqual(json.loads((work/'generation.json').read_bytes())['config'],state['config'])

class BoundedGenerationTests(unittest.TestCase):
 def test_total_budget_includes_first_and_stops_at_success(self):
  for budget in (1,2,3):
   first={'id':'trial','status':'numeric_fail','model_calls':1,'origin':'model'}
   def fix(*args,**kwargs):
    n=fix.calls+2;fix.calls+=1;return dict(first,status='provisional_pass' if n==3 else 'numeric_fail',model_calls=n)
   fix.calls=0
   with patch.object(generation,'prepare',return_value={'id':'trial'}),patch.object(generation,'resume',return_value=first),patch.object(generation,'repair',side_effect=fix) as repair:
    result=generation.run_bounded('softmax_v1',budget=budget)
   self.assertEqual(result['model_calls'],budget);self.assertEqual(repair.call_count,budget-1)
 def test_unknown_validation_or_model_result_never_redispatches(self):
  for status in ('model_result_unknown','validation_unknown','rechecking','heldout_fail'):
   state={'id':'trial','status':status,'model_calls':1,'origin':'model'}
   with patch.object(generation,'prepare',return_value={'id':'trial'}),patch.object(generation,'resume',return_value=state),patch.object(generation,'repair',side_effect=AssertionError('redispatch')):
    self.assertIs(generation.run_bounded('softmax_v1',budget=3),state)
 def test_recorded_unknown_exception_is_terminal_without_retry(self):
  with tempfile.TemporaryDirectory() as tmp,patch.object(generation,'RUNS',Path(tmp)):
   folder=Path(tmp)/'trial';folder.mkdir();state={'id':'trial','origin':'model','model_calls':1,'status':'model_result_unknown'}
   def unknown(*args):
    save(folder/'generation.json',state)
    raise TimeoutError('recorded unknown')
   with patch.object(generation,'prepare',return_value={'id':'trial'}),patch.object(generation,'resume',side_effect=unknown),patch.object(generation,'repair',side_effect=AssertionError('redispatch')):
    self.assertEqual(generation.run_bounded('softmax_v1',budget=3),state)
 def test_run_cli_keeps_single_request_explicit(self):
  with patch('sys.argv',['generation','run','--task','softmax_v1','--budget','1']),patch.object(generation,'run_bounded',return_value={'status':'provisional_pass'}) as run:
   self.assertEqual(generation.main(),0)
  self.assertEqual(run.call_args.kwargs['budget'],1)

if __name__=='__main__':unittest.main()
