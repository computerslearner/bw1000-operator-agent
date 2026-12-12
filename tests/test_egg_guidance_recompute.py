import copy
import unittest

from analysis.egg_guidance_recompute import raw_pair,shape_result


def arm(value):return {'samples_us':[value]*9}


class RecomputeTests(unittest.TestCase):
    def test_declared_speedup_cannot_override_raw_samples(self):
        p={'status':'measured','speedup':2.,'raw':{'reference':arm(20.),'candidate':arm(10.)}}
        self.assertEqual(raw_pair(p)[:2],(2.,True))
        p['speedup']=3.
        with self.assertRaisesRegex(ValueError,'differs'):raw_pair(p)

    def test_aa_failure_cannot_be_hidden_in_final_verdict(self):
        control={'reference':arm(10.),'candidate':arm(10.),'speedup':1.}
        calibration={'controls':[control,copy.deepcopy(control)],'gate':{'minimum_gain':.03,'passed':True}}
        pair={'status':'measured','speedup':2.,'stable':True,'gain':.03,
              'raw':{'reference':arm(20.),'candidate':arm(10.)}}
        result={'rows':{'L01':{'pairs':{'parent_static':pair},
                'calibration':{'parent':calibration,'static':copy.deepcopy(calibration)}}}}
        self.assertEqual(shape_result([result]*3,'L01','parent_static')['verdict'],'win')
        changed=copy.deepcopy(result)
        changed['rows']['L01']['calibration']['parent']['controls'][0]['candidate']['samples_us']=[20.]*9
        with self.assertRaisesRegex(ValueError,'A/A ratio differs'):
            shape_result([result,changed,result],'L01','parent_static')

    def test_cross_process_span_blocks_confirmation(self):
        control={'reference':arm(10.),'candidate':arm(10.),'speedup':1.}
        calibration={'controls':[control,copy.deepcopy(control)],'gate':{'minimum_gain':.03,'passed':True}}
        rows=[]
        for v in (2.,2.,3.):
            pair={'status':'measured','speedup':v,'stable':True,'gain':.03,
                  'raw':{'reference':arm(10*v),'candidate':arm(10.)}}
            rows.append({'rows':{'L01':{'pairs':{'parent_static':pair},
                        'calibration':{'parent':calibration,'static':calibration}}}})
        result=shape_result(rows,'L01','parent_static')
        self.assertFalse(result['stable']);self.assertEqual(result['verdict'],'unconfirmed')


if __name__=='__main__':unittest.main()
