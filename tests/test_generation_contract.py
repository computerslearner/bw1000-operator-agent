import hashlib,json,unittest
from agent import generation
from runner.task_registry import get_task_adapter

class ContractGenerationTests(unittest.TestCase):
 def test_context_contains_no_full_kernel_example_and_keeps_legacy(self):
  a=get_task_adapter('rmsnorm_v1')
  old=generation.context(a,include_contract=True,policy='complete_module_v3')
  from pathlib import Path
  from unittest.mock import patch
  original=Path.read_text
  def guarded(path,*args,**kwargs):
   if path.is_relative_to(generation.ROOT/'kernels'):raise AssertionError('new context read a complete kernel example')
   return original(path,*args,**kwargs)
  with patch.object(Path,'read_text',guarded):
   new=generation.context(a,include_contract=True,policy='contract_source_v6',feedback='targeted_v1')
  self.assertIn('example',old)
  self.assertFalse(any(k in new for k in ('example','example_path','example_sha256')))
  self.assertNotIn('def build(',new['platform_api']['text'])
  self.assertIn('reference',new)
 def test_stop_ast_preserves_original_source_without_appending_marker(self):
  from agent.generation_contract import source_bundle
  s='import torch\ndef build(n,*,block=256,threads=128):\n    return n\n'
  self.assertEqual(source_bundle(s)['files'][0]['content'],s)
  for bad in [s+'def build(n):\n    return n\n','def build(:', 'def build(n,*,block=256,threads=128):\n    pass\n']:
   with self.assertRaises((ValueError,SyntaxError)):source_bundle(bad)
 def test_unique_patch_checks_hash_occurrence_and_reconstructs_whole_source(self):
  from agent.generation_contract import apply_edits
  s='def build(n,*,block=256,threads=128):\n    return n+1\n';h=hashlib.sha256(s.encode()).hexdigest()
  patch={'parent_source_sha256':h,'edits':[{'old':'return n+1','new':'return n+2'}]}
  out,receipt=apply_edits(s,patch)
  self.assertIn('return n+2',out);self.assertEqual(receipt['applications'],1)
  for wrong in [{**patch,'parent_source_sha256':'0'*64},{**patch,'edits':[{'old':'absent','new':'x'}]},{**patch,'edits':[{'old':'n','new':'x'}]}]:
   with self.assertRaises(ValueError):apply_edits(s,wrong)
 def test_overlapping_possible_matches_are_not_unique(self):
  from agent.generation_contract import apply_edits
  s='def build(n,*,block=256,threads=128):\n    return 111\n'
  with self.assertRaises(ValueError):apply_edits(s,{'parent_source_sha256':hashlib.sha256(s.encode()).hexdigest(),'edits':[{'old':'11','new':'2'}]})
 def test_patch_does_not_execute_source_and_requires_complete_rebuild(self):
  from agent.generation_contract import apply_edits
  s='def build(n,*,block=256,threads=128):\n    return n\n'
  with self.assertRaises(SyntaxError):apply_edits(s,{'parent_source_sha256':hashlib.sha256(s.encode()).hexdigest(),'edits':[{'old':'return n','new':'return ('}]})
 def test_delivery_cannot_accept_absent_or_wrong_receipt(self):
  from agent.generation_evidence import require_delivery
  with self.assertRaises(ValueError):require_delivery({'task':'reduce_sum_v1','candidate':'0'*64,'manifest_sha256':'1'*64})


class SourceBoundaryTests(unittest.TestCase):
 def test_host_library_and_project_lookup_are_rejected(self):
  from agent.generation_contract import source_bundle
  for body in ['import torch\ndef build(n,*,block=256,threads=128):\n    return torch.sum(n)\n','from torch import matmul as mm\ndef build(n,*,block=256,threads=128):\n    return mm(n,n)\n','from kernels.hcu import reduce_sum_fp16\ndef build(n,*,block=256,threads=128):\n    return n\n']:
   with self.assertRaises(ValueError):source_bundle(body)
 def test_shared_first_fork_is_logical_not_a_physical_model_call(self):
  import tempfile
  from pathlib import Path
  from unittest.mock import patch
  from runner.contract import report_run_id
  from runner.process import save
  from agent.generation_evidence import ref
  from agent.generation_fork import fork
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);first=root/report_run_id();first.mkdir();base=json.loads(generation.CONFIG.read_bytes());base['model'].update(generation_policy='contract_source_v6',generation_repair='rewrite');save(root/'A.json',base);b=json.loads(json.dumps(base));b['model']['generation_repair']='localized_v1';save(root/'B.json',b);payload={'generation_policy':'contract_source_v6'};save(first/'prompt.json',payload);save(first/'prepared_request.json',generation.generation_advisor(base['model']).request_data(payload));save(first/'generation.json',{'id':first.name,'origin':'model','model_calls':1,'status':'failed','config':ref(root/'A.json'),'prepared_sha256':ref(first/'prepared_request.json')['sha256'],'attempts':[{'index':1,'directory':str(first),'request_sha256':'0'*64,'response_sha256':'1'*64}]})
   with patch.object(generation,'RUNS',root),patch('agent.model_backends.ChatCompletionsBackend.dispatch',side_effect=AssertionError('unexpected model call')):
    child=fork(first.name,root/'B.json')
   self.assertEqual(child['model_calls'],1);self.assertEqual(child['shared_first']['new_physical_calls'],0);self.assertEqual(child['attempts'][0]['directory'],str(first))

class DeliveryProvenanceTests(unittest.TestCase):
 def test_extra_pairs_must_be_unique_and_complete_not_just_shape_counts(self):
  from agent.generation_evidence import complete_extra_pairs
  import copy
  cases={'a':{'shape':[1,3]},'b':{'shape':[2,3]}}
  rows=[{'shape':s,'seed':seed,'check':{'status':'provisional_pass'},'lifecycle':{'status':'provisional_pass'}} for s in ([1,3],[2,3]) for seed in (17,19)]
  self.assertTrue(complete_extra_pairs(list(reversed(rows)),cases,[17,19]))
  rows[1]=copy.deepcopy(rows[0]);self.assertFalse(complete_extra_pairs(rows,cases,[17,19]))
 def test_model_origin_is_required_even_if_source_and_device_receipts_are_present(self):
  from agent.generation_evidence import model_lineage
  for origin in ('replay','registered',None):
   with self.assertRaises(ValueError):model_lineage({'origin':origin,'model_calls':1,'candidate':'0'*64})
 def test_model_bytes_receipts_and_example_free_request_are_checked(self):
  import tempfile
  from pathlib import Path
  from types import SimpleNamespace
  from unittest.mock import patch
  from agent.generation_contract import source_bundle
  from agent.generation_evidence import model_lineage,ref
  from runner.process import save
  with tempfile.TemporaryDirectory() as temp:
   w=Path(temp);src='def build(n,*,block=256,threads=128):\n    return n+1\n'
   candidate=SimpleNamespace(id='a'*64,files={'generated.py':src.encode()},manifest={'parent_id':None,'files':{'generated.py':hashlib.sha256(src.encode()).hexdigest()}})
   save(w/'config.json',{'model':{'name':'unit-model','generation_policy':'contract_source_v6','enable_thinking':True}})
   req={'model':'unit-model','chat_template_kwargs':{'enable_thinking':True},'messages':[{'role':'user','content':json.dumps({'generation_policy':'contract_source_v6'})}]};save(w/'request.json',req)
   save(w/'response.json',{'id':'unit-receipt','model':'unit-model','choices':[{'finish_reason':'stop','message':{'content':src}}]});save(w/'normalized.json',source_bundle(src))
   def seal():save(w/'request-state.json',{'status':'parsed','request_sha256':ref(w/'request.json')['sha256'],'response_sha256':ref(w/'response.json')['sha256']})
   seal();state={'origin':'model','model_calls':1,'candidate':candidate.id,'config':ref(w/'config.json'),'attempts':[{'candidate':candidate.id,'directory':str(w),'kind':'source'}]}
   with patch('agent.generation_evidence.CandidateStore') as store:
    store.return_value.load.return_value=candidate
    self.assertTrue(model_lineage(state)['source_bytes_match'])
    req['messages'][0]['content']=json.dumps({'generation_policy':'contract_source_v6','example':'complete target code'});save(w/'request.json',req);seal()
    with self.assertRaises(ValueError):model_lineage(state)
    req['messages'][0]['content']=json.dumps({'generation_policy':'contract_source_v6'});save(w/'request.json',req);seal()
    raw=json.loads((w/'response.json').read_bytes());raw['choices'][0]['message']['content']=src.replace('n+1','n+2');save(w/'response.json',raw)
    with self.assertRaises(ValueError):model_lineage(state)

if __name__=='__main__':unittest.main()
