import unittest,json,tempfile
from pathlib import Path
from agent.generation_boundaries import specs,complete,first_failure

class BoundaryValidationTests(unittest.TestCase):
 def test_exact_unique_visible_boundary_coverage_is_required(self):
  expected=specs('layernorm_compat_v1','contract_boundaries_v2');rows=[{'input':d,'checks':[{'status':'provisional_pass'}]*2,'lifecycle':{'status':'provisional_pass'}} for d in expected]
  self.assertTrue(complete(rows,'layernorm_compat_v1','contract_boundaries_v2'))
  self.assertFalse(complete([],'layernorm_compat_v1','contract_boundaries_v2'))
  rows[1]=rows[0];self.assertFalse(complete(rows,'layernorm_compat_v1','contract_boundaries_v2'))
  self.assertTrue(complete([],'layernorm_compat_v1','uniform_v1'))
 def test_public_tail_inputs_are_required_only_in_v3(self):
  old=specs('layernorm_compat_v1','contract_boundaries_v2')
  new=specs('layernorm_compat_v1','contract_boundaries_v3')
  self.assertEqual(new[:3],old)
  self.assertEqual([(r['shape'], r['base'], r['tail_delta']) for r in new[3:]], [([7,1003],0.75,-0.03125),([129,4097],0.75,-0.03125)])
  rows=[{'input':r,'checks':[{'status':'provisional_pass'}]*2,'lifecycle':{'status':'provisional_pass'}} for r in new]
  self.assertTrue(complete(rows,'layernorm_compat_v1','contract_boundaries_v3'))
  self.assertFalse(complete(rows[:3],'layernorm_compat_v1','contract_boundaries_v3'))
  rows[-1]['checks']=[{'status':'numeric_fail'}]*2
  self.assertFalse(complete(rows,'layernorm_compat_v1','contract_boundaries_v3'))
  self.assertEqual(first_failure(rows)['input'],new[-1])
  self.assertEqual(specs('rmsnorm_v1','contract_boundaries_v3'),[])
 def test_residual_public_profile_and_exact_checks(self):
  import torch
  from agent.generation_boundaries import RESIDUAL_PROFILE, boundary_inputs
  from tasks.residual_rmsnorm_v1.reference import reference
  self.assertEqual(specs('residual_rmsnorm_v1','contract_boundaries_v3'),[])
  public=specs('residual_rmsnorm_v1',RESIDUAL_PROFILE)
  self.assertEqual(len(public),4)
  with self.assertRaises(ValueError):specs('layernorm_compat_v1',RESIDUAL_PROFILE)
  rows=[]
  for case in public:
   x,r,g=boundary_inputs(case)
   total=x.float()+r.float()
   u=total.half().float()
   a,b=(total,u) if case['consumer']=='numerator' else (u,total)
   alternate=(a*torch.rsqrt(b.square().mean(-1,keepdim=True)+1e-5)*g.float()).half()
   expected=reference(x,r,g)
   self.assertTrue(bool((expected==case['gamma']).all()))
   self.assertNotEqual(alternate[0,-1],expected[0,-1])
   rows.append({'input':case,'checks':[{'status':'provisional_pass'}]*2,'comparison':{'atol':0.,'rtol':0.},'lifecycle':{'status':'provisional_pass'}})
  self.assertTrue(complete(rows,'residual_rmsnorm_v1',RESIDUAL_PROFILE))
  rows[0]['comparison']['atol']=0.001
  self.assertFalse(complete(rows,'residual_rmsnorm_v1',RESIDUAL_PROFILE))
 def test_public_residual_feedback_contains_both_measured_failures(self):
  from agent.generation_boundaries import RESIDUAL_PROFILE
  rows=[{'input':s,'checks':[{'status':'numeric_fail','bad_element_count':7,'first_violation':{'position':[0,0]}}],'lifecycle':{'status':'provisional_pass'},'secret':'PRIVATE'} for s in specs('residual_rmsnorm_v1',RESIDUAL_PROFILE)]
  data=first_failure(rows)
  self.assertEqual(data['kind'],'public_residual_rounding')
  self.assertEqual([o['input']['consumer'] for o in data['observations']],['numerator','statistic'])
  self.assertNotIn('PRIVATE',json.dumps(data))
 def test_unapplied_edit_keeps_only_the_same_parents_sent_public_observation(self):
  from hashlib import sha256
  from agent.generation_diagnostics import augment
  from agent.generation_evidence import ref
  from runner.process import save
  files={'generated.py':'parent source'}
  hashes={k:sha256(v.encode()).hexdigest() for k,v in files.items()}
  public={'kind':'public_residual_rounding','observations':[{'case_id':'D07'}]}
  with tempfile.TemporaryDirectory() as tmp:
   w=Path(tmp)
   proof=w/'validation.json'
   save(proof,{'candidate':'P','source_hashes':hashes,'visible_failure':public,'hidden_example':'SECRET'})
   save(w/'parent_state.json',{'id':'run','task':'residual_rmsnorm_v1','candidate':'P','independent_validation':ref(proof)})
   req=w/'request.json'
   save(req,{'messages':[{'content':json.dumps({'previous_result':{'visible_counterexample':public}})}]})
   state={'id':'run','task':'residual_rmsnorm_v1','stage':'generate','parent_candidate':'P',
          'attempts':[{'kind':'point_patch','request_sha256':ref(req)['sha256']}]}
   restored=augment({'prior_files':files},state,w)
   self.assertEqual(restored['visible_counterexample'],public)
   self.assertNotIn('SECRET',json.dumps(restored))
   for change,src in [({'parent_candidate':'Q'},files), ({'candidate':'Q'},files), ({},{'generated.py':'changed'})]:
    self.assertNotIn('visible_counterexample',augment({'prior_files':src},{**state,**change},w))
   checkpoint=w/'checkpoint.json'
   save(checkpoint,state)
   shared={'run_id':'run','state':ref(checkpoint),'edit_parent':ref(w/'parent_state.json')}
   child={**state,'id':'new-run','shared_checkpoint':shared}
   self.assertEqual(augment({'prior_files':files},child,w)['visible_counterexample'],public)
   self.assertNotIn('visible_counterexample',augment({'prior_files':files},{**state,'id':'new-run'},w))
   for change in [{'run_id':'other'}, {'edit_parent':ref(checkpoint)}]:
    with self.assertRaisesRegex(ValueError,'shared repair checkpoint'):
     augment({'prior_files':files},{**child,'shared_checkpoint':{**shared,**change}},w)
   save(req,{'messages':[]})
   with self.assertRaisesRegex(ValueError,'request changed'):
    augment({'prior_files':files},state,w)

 def test_unresolved_validation_never_starts_a_model_repair(self):
  from agent.generation_flow import repair
  for status in ('validation_unknown','rechecking'):
   state={'status':status,'model_calls':1}
   self.assertIs(repair(Path('/unused'),state,3),state)
   self.assertEqual(state['model_calls'],1)
 def test_feedback_is_actual_boundary_not_onehot_or_hidden_uniform(self):
  from agent.generation_diagnostics import augment
  from agent.generation_evidence import ref
  from runner.process import save
  row={'input':specs('layernorm_compat_v1','contract_boundaries_v2')[0],'checks':[{'status':'numeric_fail','first_violation':{'position':[0,8191],'reference':-9.8203125,'candidate':-9.9140625,'threshold':0.0201416015625}}]*2,'lifecycle':{'status':'provisional_pass'}}
  failure=first_failure([row]);self.assertEqual(failure['candidate_intermediates'],'unknown')
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'report.json';save(p,{'candidate':'a'*64,'visible_failure':failure,'hidden_secret':'PRIVATE_NONCE'})
   data=augment({'prior_files':{}},{'candidate':'a'*64,'independent_validation':ref(p)},Path(tmp))
   self.assertNotIn('one-hot',data['counterexample_interpretation']);self.assertNotIn('PRIVATE_NONCE',json.dumps(data))

if __name__=='__main__':unittest.main()
