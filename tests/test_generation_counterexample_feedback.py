import json,tempfile,unittest
from pathlib import Path
from agent.generation_diagnostics import augment
from agent.generation_evidence import ref
from runner.process import save

class CounterexampleBoundaryTests(unittest.TestCase):
 def test_only_visible_observation_and_own_source_locations_are_feedback(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'validation.json';visible={'shape':[1,256],'nonzero':[0,127],'reference':1.,'candidate':[2.,2.]}
   save(p,{'candidate':'a'*64,'visible_failure':visible,'hidden_secret':'PRIVATE_EVALUATION_NONCE','extra_seed':[1237,1291]})
   state={'candidate':'a'*64,'independent_validation':ref(p)}
   feedback=augment({'prior_files':{'generated.py':'def build(n):\n    x=n+1\n    return x\n'}},state,Path(tmp))
   self.assertEqual(feedback['visible_counterexample'],visible)
   self.assertTrue(feedback['source_locations'])
   self.assertNotIn('PRIVATE_EVALUATION_NONCE',json.dumps(feedback))
   self.assertNotIn('extra_seed',feedback)
   with self.assertRaises(ValueError):augment({},dict(state,candidate='b'*64),Path(tmp))

class ProductRoundingTests(unittest.TestCase):
 def row(self, p, dot, c):
  from agent.generation_diagnostics import adjacent_product_rounding
  return adjacent_product_rounding({"P_fp32":p,"independent_fp64_dot":dot,"C_fp16":c})

 def test_midpoint_directions_subnormal_and_ties(self):
  for sign in (1, -1):
   with self.subTest(sign=sign):
    hit=self.row(sign*2.247070074081421, sign*2.2470712536014616, sign*2.24609375)
    self.assertEqual(hit['midpoint'],sign*2.2470703125)
    self.assertLess(hit['formal_minus_midpoint']*hit['independent_minus_midpoint'],0)
    self.assertFalse(hit['exact_midpoint_tie'])
    tie=self.row(sign*2**-25,sign*2**-24,0.)
    self.assertTrue(tie['exact_midpoint_tie'])
    self.assertEqual(tie['midpoint'],sign*2**-25)

 def test_non_evidence_is_omitted(self):
  for args in ((1.,1.0001,1.),(1.,2.,1.),(1.,1.001,2.),(1.,float('nan'),1.),
               (1.,float('inf'),1.),(70000.,2.,1.),(None,1.,1.),(-0.,0.,0.)):
   with self.subTest(args=args):self.assertIsNone(self.row(*args))

 def test_order_probe_restarts_partial_sum_at_sixteen(self):
  from agent.generation_product_probe import order_probe
  values=[2048.*8192]+[0.]*15+[1.,1.,-2048.*8192]
  probed=order_probe(values,0.)
  self.assertEqual(probed['forward_k']['product_fp32'],0.)
  self.assertEqual(probed['groups_of_16_then_forward']['product_fp32'],2.)
  self.assertIsNone(order_probe([],0.))
  self.assertIsNone(order_probe([float('inf')],0.))

 def test_order_probe_binds_public_case_and_input_file(self):
  import torch
  from unittest.mock import patch
  from agent.generation_product_probe import public_order_probes
  from runner.observation import digest
  with tempfile.TemporaryDirectory() as tmp, patch('runner.contract.ROOT',Path(tmp)):
   directory=Path(tmp)/'results/inputs'
   directory.mkdir(parents=True)
   path=directory/'input.pt'
   torch.save({'a':torch.ones(1,2,dtype=torch.float16),'b':torch.ones(2,1,dtype=torch.float16)},path)
   case={'status':'numeric_fail','case_id':'public','first_violation':{'position':[0,0],
         'reference_stages':{'position':[0,0],'P_fp32':2.,'C_fp16':2.}}}
   report={'source_candidate_id':'c','task_key':'matmul_v1','correctness':{'cases':[case]},
           'inputs':{'cases':{'public':{'file':str(path),'file_sha256':digest(path)}}}}
   ev=Path(tmp)/'report.json';save(ev,report)
   state={'candidate':'c','task':'matmul_v1','evaluation':str(ev),'evaluation_sha256':digest(ev)}
   points=public_order_probes(state,[case,dict(case,case_id='hidden')])
   self.assertEqual(len(points),1)
   self.assertTrue(points[0]['cpu_order_probes']['forward_k']['matches_formal_fp32'])
   path.write_bytes(b'changed')
   with self.assertRaisesRegex(ValueError,'digest changed'):public_order_probes(state,[case])

 def test_only_matching_public_failures_and_parent_calls(self):
  src="import tilelang.language as L\nL.gemm(a,b,c)\nx=L.Cast('float16',c)\nfake.gemm(a,b,c)\n# L.gemm(a,b,c)\n"
  stages=dict(position=[2,3],P_fp32=2.247070074081421,independent_fp64_dot=2.2470712536014616,C_fp16=2.24609375)
  bad=dict(status='numeric_fail',case_id='dev',first_violation={'position':[2,3],'reference_stages':stages})
  cases=[bad,dict(bad,status='provisional_pass'),dict(bad,first_violation={'position':[0,0],'reference_stages':stages})]
  def run(task,status='numeric_fail'):
   return augment({'prior_files':{'g.py':src},'failures':cases},{'task':task,'status':status},None)
  report=run('matmul_v1')['product_rounding_diagnostic']
  self.assertEqual(len(report['visible_points']),1)
  self.assertEqual([(s['line'],s['op']) for s in report['parent_source_sites']],[(2,'gemm'),(3,'Cast')])
  self.assertNotIn('product_rounding_diagnostic',run('reduce_sum_v1'))
  self.assertNotIn('product_rounding_diagnostic',run('matmul_v1','heldout_fail'))


if __name__=='__main__':unittest.main()
