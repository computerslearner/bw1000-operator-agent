import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from operator_bench import fixed_live_conditions as conditions
from operator_bench.budget_agent import BudgetTask, run_budget


class CommonConditionsTests(unittest.TestCase):
    def test_current_conditions_lock_both_tasks_and_keep_tolerance_provisional(self):
        c=conditions.load_conditions()
        self.assertEqual(c['common']['decision_budget'],2)
        self.assertEqual(c['tasks']['OP02']['candidate_order'],[2,4])
        self.assertEqual(c['tasks']['OP06']['candidate_order'],[32])
        self.assertEqual(c['common']['tolerance_status'],'provisional')
        self.assertEqual(c['common']['extra_remeasurements'],0)
        self.assertEqual(len(c['tasks']['OP02']['inputs']),19)
        self.assertEqual(len(c['tasks']['OP06']['inputs']),18)

    def test_changed_budget_space_or_tolerance_is_rejected(self):
        original=conditions.load_conditions()
        for field in ('budget','space','tolerance'):
            c=copy.deepcopy(original)
            if field=='budget':c['common']['decision_budget']=3
            elif field=='space':c['tasks']['OP06']['candidate_order']=[32,64]
            else:c['common']['tolerance_status']='frozen'
            with tempfile.TemporaryDirectory() as temp:
                p=Path(temp)/'conditions.json';p.write_text(json.dumps(c),encoding='utf-8')
                with self.assertRaises(ValueError):conditions.load_conditions(p)

    def test_source_or_input_hash_drift_is_rejected(self):
        original=conditions.load_conditions()
        for field in ('source','input'):
            c=copy.deepcopy(original)
            if field=='source':c['source_sha256'][next(iter(c['source_sha256']))]='0'*64
            else:c['tasks']['OP02']['inputs'][0]['file_sha256']='0'*64
            with tempfile.TemporaryDirectory() as temp:
                p=Path(temp)/'conditions.json';p.write_text(json.dumps(c),encoding='utf-8')
                with self.assertRaises(ValueError):conditions.load_conditions(p)

    def test_measured_shape_inputs_must_match_the_common_manifest(self):
        c=conditions.load_conditions()
        manifest=c['tasks']['OP02']
        by_case={r['case_id']:r['input_sha256'] for r in manifest['inputs']}
        measured=dict(shapes={sid:dict(input_sha256=by_case[sid+'-random-2026']) for sid in manifest['contract']['shapes']})
        conditions.validate_measurement(c,'OP02',measured)
        measured['shapes']['R01']['input_sha256']='other'
        with self.assertRaises(ValueError):conditions.validate_measurement(c,'OP02',measured)

    def test_model_override_cannot_silently_change_the_comparison(self):
        c=conditions.load_conditions()
        with patch.dict('os.environ',{'OPLAB_MODEL':'other-model'}):
            with self.assertRaises(ValueError):conditions.validate_model(c)

    def test_runtime_record_does_not_claim_formal_readiness(self):
        c=conditions.load_conditions()
        with patch.object(conditions,'check_runtime',return_value={'device':'fixture'}):
            r=conditions.audit(c,runtime=True)
        self.assertEqual(r['status'],'conditions_ready_provisional')
        self.assertFalse(r['formal_ready'])
        self.assertFalse(r['model_requested'])
        self.assertFalse(r['benchmark_executed'])

    def test_cache_preparation_runs_once_before_baseline_and_cost_is_saved(self):
        events=[]
        def prepare():events.append('prepare');return {'cache_policy':'fixture'}
        def evaluate(value,directory):
            events.append(value)
            return dict(bk=value,correct=True,elapsed_seconds=1.,shapes={})
        task=BudgetTask('bk',(16,32),16,lambda:{},evaluate,None,
                        lambda x:x,lambda a,b:1.,(),prepare=prepare)
        with tempfile.TemporaryDirectory() as temp:
            r=run_budget(task,'fixed',1,Path(temp)/'run.json')
        self.assertEqual(events,['prepare',16,32])
        self.assertIn('preparation_seconds',r['costs'])
        self.assertEqual(r['preparation']['cache_policy'],'fixture')

    def test_both_adapters_bind_the_same_conditions_without_gpu_or_model_calls(self):
        c=conditions.load_conditions()
        for task_id,module in conditions.adapters().items():
            task=c['tasks'][task_id]
            parameter='splits' if task_id=='OP02' else 'bk'
            evaluator='evaluate_splits' if task_id=='OP02' else 'evaluate_bk'
            hashes={r['case_id']:r['input_sha256'] for r in task['inputs']}
            def evaluate(value,directory):
                return {parameter:value,'correct':True,'elapsed_seconds':1.,
                        'shapes':{sid:dict(wall_us=4.,input_sha256=hashes[sid+'-random-2026']) for sid in task['contract']['shapes']}}
            with tempfile.TemporaryDirectory() as temp:
                with patch.object(module,evaluator,side_effect=evaluate),patch.object(
                        conditions,'prepare_runtime',return_value={'cache_policy':'fixture'}):
                    r=module.run('fixed',2,Path(temp)/'run.json',conditions.DEFAULT)
            self.assertEqual(r['status'],'development_complete')
            self.assertEqual(r['common_conditions']['condition_id'],c['condition_id'])
            self.assertEqual(r['common_conditions']['shared_priors'],task['shared_priors'])

    def test_shared_priors_are_in_both_task_prompts(self):
        c=conditions.load_conditions()
        for task_id,module in conditions.adapters().items():
            choose=module.choose_splits if task_id=='OP02' else module.choose_bk
            with patch.object(module,'request_decision',return_value=({},{})) as request:
                choose([],shared_conditions=c)
            self.assertEqual(request.call_args.args[0]['shared_priors'],c['tasks'][task_id]['shared_priors'])
            self.assertEqual(request.call_args.args[0]['history'],[])

    def test_actual_model_drift_keeps_the_raw_record_when_rejected(self):
        c=conditions.load_conditions()
        m=c['model']
        record=dict(provider=m['provider'],url=m['url'],model=m['model'],reported_model='other',
                    request={k:m[k] for k in ('max_tokens','temperature','chat_template_kwargs')})
        with self.assertRaises(ValueError) as caught:conditions.validate_response(c,record)
        self.assertEqual(caught.exception.model_record,record)


if __name__=='__main__':unittest.main()
