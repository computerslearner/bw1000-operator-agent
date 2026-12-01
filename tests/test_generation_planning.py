import unittest,json,tempfile
from pathlib import Path
from unittest.mock import patch
from agent import generation
from runner.process import save
class Planning(unittest.TestCase):
 def test_default_unchanged(self):
  c=generation.read(generation.CONFIG)['model'];self.assertTrue(c['enable_thinking']);self.assertFalse(c.get('generation_check_only',False));self.assertEqual(c.get('generation_strategy','direct'),'direct')
 def test_plan_is_charged_once_and_source_prompt_is_bound(self):
  from agent.generation_planning import ensure_plan
  with tempfile.TemporaryDirectory() as t:
   folder=Path(t);config=generation.read(generation.CONFIG);config['model']['generation_strategy']='plan_then_source';save(folder/'config.json',config)
   state={'id':'fixture','task':'reduce_sum_v1','origin':'model','status':'awaiting_model','model_calls':0,'stage':'prepare','config':{'path':str(folder/'config.json'),'sha256':generation.digest(folder/'config.json')}};save(folder/'generation.json',state)
   def propose(self,payload,directory,seconds):
    save(directory/'request.json',{});save(directory/'response.json',{'choices':[{'finish_reason':'stop','message':{'content':'Use explicit FP32 accumulators; verify tails and buffers.'}}]});return 'Use explicit FP32 accumulators; verify tails and buffers.',{}
   with patch('agent.generation_planning.PlanningAdvisor.propose',new=propose):
    result=ensure_plan(folder,state,{'contract':'fixture'})
    again=ensure_plan(folder,result,{'contract':'fixture'})
   self.assertEqual(again['model_calls'],1);self.assertEqual(again['attempts'][0]['kind'],'plan');self.assertTrue(Path(again['planning']['path']).exists())
 def test_failed_plan_never_becomes_source_retry(self):
  from agent.generation_planning import ensure_plan
  with tempfile.TemporaryDirectory() as t:
   folder=Path(t);config=generation.read(generation.CONFIG);config['model']['generation_strategy']='plan_then_source';save(folder/'config.json',config)
   state={'id':'fixture','origin':'model','status':'awaiting_model','model_calls':0,'stage':'prepare','config':{'path':str(folder/'config.json'),'sha256':generation.digest(folder/'config.json')}}
   def fail(self,payload,directory,seconds):
    save(directory/'request.json',{});raise TimeoutError('unknown')
   with patch('agent.generation_planning.PlanningAdvisor.propose',new=fail):result=ensure_plan(folder,state,{})
   self.assertEqual(result['model_calls'],1);self.assertEqual(result['status'],'model_result_unknown');self.assertEqual(result['attempts'][0]['kind'],'plan')
 def test_normal_flow_two_stage_counts_plan_and_code_then_recovers(self):
  from agent.generation_planning import PlanningAdvisor
  from agent.advisor import Advisor
  with tempfile.TemporaryDirectory() as t,patch.object(generation,'RUNS',Path(t)/'runs'):
   config=generation.read(generation.CONFIG);config['model'].update(generation_strategy='plan_then_source',generation_feedback='targeted_v1');cp=Path(t)/'config.json';save(cp,config)
   initial=generation.prepare('reduce_sum_v1',config_path=cp);folder=generation.RUNS/initial['id'];seen=[]
   def plan(self,payload,directory,seconds):
    save(directory/'request.json',{});save(directory/'response.json',{'choices':[{'finish_reason':'stop','message':{'content':'Preserve precision and verify tails.'}}]});return 'Preserve precision and verify tails.',{}
   def code(self,payload,directory,seconds):
    seen.append(payload);save(directory/'request.json',{});save(directory/'response.json',{'choices':[]})
    return {'entry':'generated.py','files':[{'path':'generated.py','content':'def build(m,n,*,block=256,threads=128):\n return None\n# END_GENERATED_MODULE\n'}],'build_notes':'fixture','reason':'fixture'},{}
   def score(work,adapter,candidate,plan,run_id,**kw):
    path=Path(t)/'report.json';r={'status':'provisional_pass','source_candidate_id':candidate.id,'source_manifest_sha256':candidate.manifest_sha256,'task_hash':candidate.manifest['task_hash'],'plan':plan};save(path,r);return path,r
   with patch.object(PlanningAdvisor,'propose',new=plan),patch.object(Advisor,'propose',new=code),patch.object(generation,'evaluate',side_effect=score):
    result=generation.resume(initial['id']);again=generation.resume(initial['id'])
   self.assertEqual(result['model_calls'],2);self.assertEqual(again['model_calls'],2);self.assertEqual(len(seen),1)
   self.assertEqual(seen[0]['implementation_plan'],'Preserve precision and verify tails.');self.assertIn('shared_api_diagnostics',seen[0])
 def test_bound_document_snapshot_recovers_but_contract_drift_rejected(self):
  from agent.generation_flow import setup
  from copy import deepcopy
  import hashlib
  with tempfile.TemporaryDirectory() as t,patch.object(generation,'RUNS',Path(t)):
   state=generation.prepare('reduce_sum_v1');folder=Path(t)/state['id']
   original=generation.context
   def changed_doc(*a,**kw):
    payload=original(*a,**kw);payload['platform_api']={'text':'new doc','sha256':hashlib.sha256(b'new doc').hexdigest()};return payload
   with patch.object(generation,'context',side_effect=changed_doc):
    _,_,prompt=setup(folder,state)
   self.assertNotEqual(prompt['platform_api']['text'],'new doc')
   def changed_contract(*a,**kw):
    payload=original(*a,**kw);payload['reference']='changed';return payload
   with patch.object(generation,'context',side_effect=changed_contract),self.assertRaisesRegex(ValueError,'prepared request'):
    setup(folder,state)
if __name__=='__main__':unittest.main()
