import unittest
from operator_bench.frozen_benchmark import protocol_rules, summarize, select_timing_cases, gate_metadata


class FrozenClosureTests(unittest.TestCase):
    def test_sampling_matches_weekly_standard(self):
        p=protocol_rules()
        self.assertEqual((p['rounds'],p['warmup'],p['event_samples'],p['wall_groups'],p['wall_repeats']),
                         (3,20,50,5,50))
        self.assertEqual(p['scheduling_seed'],17)
        self.assertFalse(p['graph_capture'])

    def test_median_and_nearest_rank_p90(self):
        self.assertEqual(summarize([10.,1.,4.,2.]),{'median_us':3.,'p90_us':10.})
        for values in ([],[0.],[float('nan')],[-1.]):
            with self.assertRaises(ValueError):summarize(values)

    def test_only_ordinary_seed2026_cases_enter_timing(self):
        rows=[({'case_id':'A01-ordinary-2027'},()),({'case_id':'A01-ordinary-2026'},()),
              ({'case_id':'A04-tail-only'},()),({'case_id':'analytic-signs'},())]
        self.assertEqual([r[0]['case_id'] for r in select_timing_cases(rows)],['A01-ordinary-2026'])

    def test_gate_rejects_failed_provisional_or_mismatched_identity(self):
        binding={'task':'OP02','variant':'split1','registry_sha256':'abc','frozen_version':'v',
                 'atol':1e-3,'rtol':1e-5,'numeric_profile':'F32-v1',
                 'record':{'cases':[{'case_id':'x'}]}}
        good={'task_id':'OP02','variant':'split1','correct':True,'status':'pass','tolerance_status':'frozen',
              'registry_sha256':'abc','frozen_version':'v','cases':[{'case_id':'x','status':'pass','stages':[]}],
              'atol':1e-3,'rtol':1e-5,'numeric_profile':'F32-v1',
              'lifecycle':{'status':'pass','same_input_addresses':True}}
        gate_metadata(good,binding)
        for key,value in [('correct',False),('tolerance_status','provisional'),('task_id','OP06'),
                          ('registry_sha256','changed'),('status','fail'),('atol',1.),('numeric_profile','F16-RND-v1')]:
            with self.subTest(key=key):
                bad=dict(good);bad[key]=value
                with self.assertRaises(ValueError):gate_metadata(bad,binding)

    def test_confirmation_never_promotes_when_independent_order_reverses(self):
        from operator_bench.frozen_agent import confirmation_choice
        self.assertEqual(confirmation_choice(16,32,.99)['selected'],16)
        self.assertEqual(confirmation_choice(16,32,1.12)['selected'],32)
        self.assertEqual(confirmation_choice(1,1,None)['status'],'incumbent_retained')
        self.assertEqual(confirmation_choice(16,32,float('nan'))['selected'],16)

    def test_two_registered_parameter_spaces(self):
        from operator_bench.frozen_agent import space
        self.assertEqual(space('OP02'),('splits',1,{1:'split1',2:'split2',4:'split4'}))
        self.assertEqual(space('OP06'),('bk',16,{16:'matmul_f32_row_bk16',32:'matmul_f32_row_bk32'}))

    def test_live_prompt_uses_frozen_contract_and_only_own_feedback(self):
        from unittest.mock import patch
        from operator_bench.frozen_agent import choose
        from operator_bench.fixed_live_conditions import model_rules
        model=model_rules();p={'model':model,'shared_priors':{'OP02':{'facts':'same public prior'}}}
        contract={'task_id':'OP02','tolerance_status':'frozen'}
        history=[{'splits':1,'score':1.,'correct':True,'shapes':{'R05':{'wall_us':4}}}]
        record={'provider':model['provider'],'url':model['url'],'model':model['model'],
                'reported_model':model['model'],'request':{k:model[k] for k in ('max_tokens','temperature','chat_template_kwargs')}}
        with patch('operator_bench.frozen_agent.shared.validate_model'),patch(
                'operator_bench.frozen_agent.request_decision',return_value=({'splits':2,'reason':'test'},record)) as request:
            decision,_=choose('OP02',history,p,contract)
        self.assertEqual(decision['splits'],2)
        prompt=request.call_args.args[0]
        self.assertEqual(prompt['contract']['tolerance_status'],'frozen')
        self.assertEqual(prompt['history'],history)
        self.assertEqual(prompt['remaining_values'],[2,4])


if __name__=='__main__':unittest.main()
