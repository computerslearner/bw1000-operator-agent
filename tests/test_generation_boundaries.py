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
