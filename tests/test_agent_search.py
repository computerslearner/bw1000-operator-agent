import json
import tempfile
import unittest
from pathlib import Path

from agent.registry import Registry
from agent.search import run_search


class FakeBackend:
    def __init__(self, failures=(), confirmed=False):
        self.failures, self.confirmed = failures, confirmed
        self.profiled = []

    def evaluate(self, candidate, seconds):
        key = candidate['id']
        return {'candidate_id': key, 'status': 'numeric_fail' if key in self.failures else 'provisional_pass',
                'compile_status': 'passed', 'correct': key not in self.failures,
                'timing': {'R07': {'median_us': 10 if key == 'base' else 9, 'relative_iqr': .01}},
                'profiles': [], 'cost': {}, 'report': key}

    def profile(self, row, shape, seconds):
        self.profiled.append(row['candidate_id'])
        return {'status': 'analyzed', 'raw': {'kernel_calls': 20},
                'structured': {'observations': [{'id': 'R07:kernel_calls', 'name': 'kernel_calls', 'value': 20}]}}

    def calibrate(self, row, seconds):
        return {'status': 'calibrated', 'min_gain': .03, 'max_relative_iqr': .1}

    def confirm(self, base, row, seconds):
        return {'status': 'confirmed' if self.confirmed else 'not_confirmed', 'confirmed': self.confirmed}


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root/'kernels/hcu').mkdir(parents=True)
        (self.root/'kernels/hcu/a.py').write_text('baseline')
        (self.root/'kernels/hcu/b.py').write_text('different loading')
        self.config = {'schema_version': 'agent-search-v1', 'task_key': 'op02_f32_weekly_v2', 'baseline_id': 'base',
            'strategies': {'single': {'max_attempts': 4, 'fallback': ['buffer']},
                           'buffer': {'max_attempts': 1, 'fallback': ['single']}},
            'candidates': [dict(id='base',strategy='single',source='kernels/hcu/a.py',
                                plan={'block':256,'threads':128}, parent_id=None,single_factor='baseline'),
                           dict(id='p256',strategy='single',source='kernels/hcu/a.py',
                                plan={'block':256,'threads':256}, parent_id='base',single_factor='threads'),
                           dict(id='b256',strategy='buffer',source='kernels/hcu/b.py',
                                plan={'block':256,'threads':256},parent_id='p256',single_factor='loading_path')],
            'budgets': {'new_candidates': 2, 'model_calls': 4, 'profile_calls': 2, 'wall_seconds': 120,
                        'evaluation_seconds': 30, 'profile_seconds': 30, 'confirmation_seconds': 30},
            'protocol': {'profile_shape': 'R07', 'stagnation_limit': 3, 'max_relative_iqr': .1,
                         'min_gain_floor': .03, 'max_shape_regression': .1, 'confirmation_runs': 2}}

    def execute(self, backend=None, **kwargs):
        return run_search(self.config, Registry(self.config,self.root), backend or FakeBackend(),
                          output_dir=self.root/'output', **kwargs)

    def test_failed_candidate_cannot_be_best_and_exhaustion_keeps_baseline(self):
        state = self.execute(FakeBackend(failures=('p256',)))
        self.assertEqual(state['best_valid'], 'base')
        self.assertIsNone(state['best_improved'])
        self.assertEqual(state['outcome'], 'target_not_met')
        self.assertEqual(state['cost']['new_candidate_attempts'], 1)
        self.assertTrue((self.root/'output/trajectory.json').exists())

    def test_no_promotion_from_short_timing_without_confirmation(self):
        state = self.execute()
        self.assertEqual(state['best_observed'], 'p256')
        self.assertEqual(state['best_valid'], 'base')
        self.assertFalse(state['confirmation']['confirmed'])

    def test_confirmed_candidate_can_be_returned_but_never_changes_default(self):
        state = self.execute(FakeBackend(confirmed=True))
        self.assertEqual(state['best_improved'], 'p256')
        self.assertEqual(state['best_valid'], 'p256')
        self.assertFalse(state['default_modified'])
        self.assertEqual(state['outcome'], 'development_gain_confirmed')

    def test_f0_model_cannot_request_profile_or_see_best_or_timing(self):
        seen=[]
        def choose(payload, directory, seconds):
            seen.append(payload)
            return {'action':'stop','reason':'stop deliberately'}, {'total_tokens':12,'usage_reported':True}
        state = self.execute(policy='live', mode='F0', choose=choose)
        self.assertEqual(state['cost']['model_calls'],1)
        self.assertNotIn('best_valid',seen[0])
        self.assertNotIn('timing',seen[0]['history'][0])
        self.assertEqual(state['cost']['profile_attempts'],0)

    def test_invalid_model_decision_is_logged_without_execution(self):
        def choose(*args): return {'action':'evaluate','candidate_id':'evil','reason':'x'}, {}
        state = self.execute(policy='live', choose=choose)
        self.assertEqual(len(state['history']),1)
        self.assertEqual(state['stop_reason'],'invalid_model_decision')
        self.assertEqual(state['cost']['model_calls'],1)

    def test_zero_candidate_budget_runs_only_baseline_and_still_stops(self):
        self.config['budgets']['new_candidates']=0
        state = self.execute()
        self.assertEqual(len(state['history']),1)
        self.assertEqual(state['stop_reason'],'candidate_budget_exhausted')

    def test_per_strategy_budget_triggers_fallback_and_profiles_are_bounded(self):
        backend=FakeBackend()
        state = self.execute(backend)
        self.assertEqual([r['candidate_id'] for r in state['history']],['base','p256','b256'])
        self.assertIn('buffer',[x['to'] for x in state['strategy_switches']])
        self.assertLessEqual(len(backend.profiled),2)

    def test_three_slow_candidates_switch_strategy_without_promoting_them(self):
        baseline,p256,buffer=self.config['candidates']
        variants=[{**p256,'id':'p'+str(t),'plan':{'block':256,'threads':t}} for t in (64,512)]
        self.config['candidates']=[baseline,p256,*variants,buffer]
        self.config['budgets']['new_candidates']=4
        class SlowBackend(FakeBackend):
            def evaluate(self,candidate,seconds):
                row=super().evaluate(candidate,seconds)
                row['timing']['R07']['median_us']=10 if candidate['id']=='base' else 12
                return row
        state=self.execute(SlowBackend())
        self.assertEqual(state['strategy_switches'][0]['to'],'buffer')
        self.assertEqual(state['best_valid'],'base')
        self.assertEqual(state['cost']['new_candidate_attempts'],4)

    def test_unstable_initial_baseline_can_only_be_refreshed_by_a_stable_new_control(self):
        class RefreshBackend(FakeBackend):
            def evaluate(self,candidate,seconds):
                row=super().evaluate(candidate,seconds)
                if candidate['id']=='base': row['timing']['R07']['relative_iqr']=.3
                return row
            def calibrate(self,row,seconds):
                return {'status':'calibrated','min_gain':.03,'max_relative_iqr':.1,
                        'baseline_timing':{'R07':{'median_us':10.,'relative_iqr':.01}}}
        state=self.execute(RefreshBackend())
        self.assertEqual(state['best_valid'],'base')
        self.assertEqual(state['history'][0]['initial_timing']['R07']['relative_iqr'],.3)

    def test_unstable_self_control_stops_before_any_model_or_candidate(self):
        class UnstableBackend(FakeBackend):
            def calibrate(self,row,seconds): return {'status':'unstable'}
        state=self.execute(UnstableBackend())
        self.assertEqual(state['stop_reason'],'baseline_failed_or_unstable')
        self.assertEqual(state['cost']['new_candidate_attempts'],0)

    def test_reported_usage_is_counted_even_when_model_json_is_invalid(self):
        def choose(payload,directory,seconds):
            (directory/'response.json').write_text(json.dumps({'usage':{'total_tokens':99}}))
            raise ValueError('invalid action JSON')
        state=self.execute(policy='live',choose=choose)
        self.assertEqual(state['cost']['model_tokens'],99)
        self.assertEqual(state['cost']['model_usage_unknown_calls'],0)

    def test_integration_mode_runs_diagnostics_without_ranking_or_promotion(self):
        self.config['purpose']='integration'
        class IntegrationBackend(FakeBackend):
            def calibrate(self,row,seconds): return {'status':'unstable'}
            def confirm(self,*args): raise AssertionError('integration cannot promote')
        state=self.execute(IntegrationBackend())
        self.assertEqual(len(state['history']),3)
        self.assertEqual(state['best_valid'],'base')
        self.assertIsNone(state['best_improved'])
        self.assertEqual(state['outcome'],'integration_validated_no_performance_claim')

    def test_interrupted_run_is_persisted_as_failed_not_validated(self):
        class Interrupted(FakeBackend):
            def evaluate(self,*args): raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt): self.execute(Interrupted())
        state=json.loads((self.root/'output/trajectory.json').read_text(encoding='utf-8'))
        self.assertEqual(state['status'],'failed')
        self.assertEqual(state['stop_reason'],'interrupted')

    def test_one_invalid_action_can_be_repaired_within_the_same_model_budget(self):
        self.config['decision_repair_limit']=1
        seen=[]
        def choose(payload,directory,seconds):
            seen.append(payload)
            if len(seen)==1:
                return {'action':'profile','candidate_id':'untested','shape_id':'R07','reason':'invalid'}, {}
            return {'action':'stop','reason':'corrected'}, {}
        state=self.execute(policy='live',choose=choose)
        self.assertEqual(state['status'],'completed')
        self.assertIn('last_rejection',seen[1])
        self.assertEqual(state['cost']['model_calls'],2)


if __name__=='__main__': unittest.main()
