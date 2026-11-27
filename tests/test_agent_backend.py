import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.backend import comparison_summary
from agent.advisor import Advisor


class BackendBoundaryTests(unittest.TestCase):
    def comparison(self):
        return {'status':'diagnostic_measured','timing':{'shapes':[
            {'shape_id':f'R{i:02}','reference':{'wall_group_mean_us':{'samples_us':[10.]*15}},
             'candidate':{'wall_group_mean_us':{'samples_us':[8.]*15}}} for i in range(1,9)]}}

    def test_normal_complete_call_gate_uses_all_shapes_and_real_samples(self):
        result=comparison_summary(self.comparison())
        self.assertAlmostEqual(result['geomean_speedup'],1.25)
        self.assertAlmostEqual(result['worst_time_regression'],-.2)
        self.assertEqual(len(result['shapes']),8)

    def test_missing_shape_or_nonfinite_timing_cannot_be_confirmed(self):
        data=self.comparison();data['timing']['shapes'].pop()
        with self.assertRaises(ValueError): comparison_summary(data)
        data=self.comparison();data['timing']['shapes'][0]['candidate']['wall_group_mean_us']['samples_us'][0]=float('nan')
        with self.assertRaises(ValueError): comparison_summary(data)

    def test_one_regressed_shape_remains_visible_even_when_average_improves(self):
        data=self.comparison();data['timing']['shapes'][0]['candidate']['wall_group_mean_us']['samples_us']=[15.]*15
        self.assertAlmostEqual(comparison_summary(data)['worst_time_regression'],.5)

    def test_model_request_response_and_usage_are_saved_without_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            choice={'action':'stop','reason':'enough'}
            response={'model':'model','choices':[{'finish_reason':'stop','message':{'content':json.dumps(choice)}}],
                      'usage':{'total_tokens':13}}
            class Response:
                def __enter__(self): return self
                def __exit__(self,*args): pass
                def read(self,limit): return json.dumps(response).encode()
            config={'name':'model','base_url':'http://localhost/v1','max_tokens':1024,'temperature':0.,'timeout_seconds':30}
            with patch('urllib.request.urlopen',return_value=Response()),patch.dict('os.environ',{'HLK_MODEL_API_KEY':'do-not-save'}):
                parsed,meta=Advisor(config).propose({'history':[]},Path(directory),10)
            self.assertEqual(parsed,choice);self.assertEqual(meta['total_tokens'],13)
            self.assertNotIn('do-not-save',(Path(directory)/'request.json').read_text(encoding='utf-8'))
            self.assertTrue((Path(directory)/'response.json').exists())

    def test_truncated_model_response_is_not_treated_as_a_valid_action(self):
        with tempfile.TemporaryDirectory() as directory:
            class Response:
                def __enter__(self): return self
                def __exit__(self,*args): pass
                def read(self,limit): return json.dumps({'model':'model','choices':[{'finish_reason':'length','message':{'content':'{}'}}]}).encode()
            config={'name':'model','base_url':'http://localhost/v1','max_tokens':1024,'temperature':0.,'timeout_seconds':30}
            with patch('urllib.request.urlopen',return_value=Response()):
                with self.assertRaises(ValueError): Advisor(config).propose({},Path(directory),10)


if __name__=='__main__': unittest.main()
