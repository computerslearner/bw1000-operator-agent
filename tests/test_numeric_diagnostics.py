import unittest,torch
from runner.weekly import inspect_output
class NumericDiagnostics(unittest.TestCase):
 def test_first_violation_is_not_max_absolute_error(self):
  expected=torch.tensor([100.,0.,0.]);actual=torch.tensor([100.1,.02,.03])
  r=inspect_output((),(),actual,expected,atol=.001,rtol=.01)
  self.assertEqual(r['worst_position'],[0]);self.assertEqual(r['first_violation']['position'],[1])
  self.assertGreater(r['first_violation']['absolute_error'],r['first_violation']['threshold'])
  self.assertEqual(r['first_violation']['reference'],0.)
 def test_no_violation_has_no_failure_witness(self):
  r=inspect_output((),(),torch.ones(2),torch.ones(2),atol=0.,rtol=0.)
  self.assertNotIn('first_violation',r)
 def test_reference_stages_do_not_invent_candidate_values(self):
  from runner.numeric_diagnostics import reference_stages
  from tasks.matmul_bias_silu_v1.reference import TASK
  a=torch.tensor([[.25,.5]],dtype=torch.float16);b=torch.tensor([[.5],[.25]],dtype=torch.float16);bias=torch.tensor([.1],dtype=torch.float16)
  s=reference_stages(TASK,(a,b,bias),[0,0]);self.assertEqual(s['P_fp32'],.25)
  self.assertEqual(s['candidate_intermediates'],'unknown');self.assertEqual(s['C_fp16'],.25)
if __name__=='__main__':unittest.main()
