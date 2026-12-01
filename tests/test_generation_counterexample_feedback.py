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

if __name__=='__main__':unittest.main()
