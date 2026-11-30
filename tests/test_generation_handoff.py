import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from agent import generation,generation_flow
from runner.process import save

class GenerationHandoff(unittest.TestCase):
 def test_normal_default_requires_full_evaluation(self):
  model=json.loads(generation.CONFIG.read_bytes())['model']
  self.assertFalse(model.get('generation_check_only',False))
  self.assertTrue(model['enable_thinking'])
 def test_full_report_guard_rejects_silent_timing_omission(self):
  from agent.generation_flow import require_full_report
  state={'candidate':'a','manifest_sha256':'b','plan':{'block':256,'threads':128}}
  report={'source_candidate_id':'a','source_manifest_sha256':'b','plan':state['plan'],
          'status':'provisional_pass','timing':{'status':'skipped','shapes':[]}}
  with self.assertRaisesRegex(ValueError,'full'):require_full_report(report,state,8)
  report['timing']={'status':'failed','shapes':[{} for _ in range(8)]}
  with self.assertRaisesRegex(ValueError,'full'):require_full_report(report,state,8)
  report['timing']={'status':'diagnostic_measured','shapes':[{} for _ in range(8)]}
  require_full_report(report,state,8)
 def test_project_repairs_numeric_failure_and_returns_complete_baseline(self):
  from agent import workflow_steps
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);runs=root/'runs';folder=runs/'fixture';folder.mkdir(parents=True);work=root/'stage';work.mkdir()
   failed={'id':'fixture','status':'numeric_fail','model_calls':1}
   passed={'id':'fixture','status':'provisional_pass','model_calls':2,'candidate':'a','evaluation':'check-only','evaluation_sha256':'old'}
   save(folder/'generation.json',failed)
   full={'path':'full-evaluation','sha256':'new'}
   with patch.object(generation,'RUNS',runs),patch.object(generation,'prepare',return_value={'id':'fixture'}),patch.object(generation,'resume',return_value=failed),patch.object(generation,'repair',return_value=passed) as repair,patch.object(generation,'complete_evaluation',return_value=full) as complete:
    result=workflow_steps.generate({'task':'add_relu_fp16_v1','mode':'model','repair_budget':3},work)
   self.assertEqual(repair.call_count,1);self.assertEqual(complete.call_count,1)
   self.assertEqual(result['evaluation'],full);self.assertTrue(result['timing_available'])
 def test_unknown_result_is_never_repaired_by_project(self):
  from agent import workflow_steps
  with tempfile.TemporaryDirectory() as tmp:
   work=Path(tmp)
   with patch.object(generation,'prepare',return_value={'id':'fixture'}),patch.object(generation,'resume',return_value={'id':'fixture','status':'model_result_unknown','model_calls':1}),patch.object(generation,'repair') as repair:
    with self.assertRaisesRegex(RuntimeError,'unresolved'):workflow_steps.generate({'task':'add_relu_fp16_v1','mode':'model','repair_budget':3},work)
   repair.assert_not_called()
if __name__=='__main__':unittest.main()
