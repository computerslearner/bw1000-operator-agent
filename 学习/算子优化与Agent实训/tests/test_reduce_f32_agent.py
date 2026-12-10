import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from operator_bench import reduce_f32_agent as agent


def measured(splits,wall=4.0,correct=True):
    return dict(splits=splits,correct=correct,elapsed_seconds=1.,
                shapes={f'R{i:02d}':dict(wall_us=wall,event_us=wall,input_sha256=f'input-{i}') for i in range(1,9)})


class ReduceAgentTests(unittest.TestCase):
    def test_contract_fixes_dtype_block_and_complete_call(self):
        c=agent.contract()
        self.assertEqual(c['allowed_splits'],[1,2,4])
        self.assertEqual(c['baseline_splits'],1)
        self.assertEqual(c['block'],256)
        self.assertEqual(c['numeric_profile'],'F32-v1')
        self.assertEqual(c['score_shapes'],['R05','R06'])
        self.assertEqual(c['correctness_cases'],19)

    def test_decision_is_strict_and_no_other_knobs_are_allowed(self):
        self.assertEqual(agent.validate_splits(dict(splits=2,reason='test'))['splits'],2)
        for d in [dict(splits=True,reason='x'),dict(splits='2',reason='x'),dict(splits=8,reason='x'),
                  dict(splits=2,reason=''),dict(splits=2,reason=7),dict(splits=2,reason='x',block=128)]:
            with self.subTest(value=d),self.assertRaises(ValueError):agent.validate_splits(d)

    def test_second_live_request_gets_first_real_measurement_and_slow_candidates_keep_baseline(self):
        seen=[]
        def choose(history):
            seen.append(json.loads(json.dumps(history)))
            return dict(splits=2 if len(seen)==1 else 4,reason='fixture'),{'request_seconds':0.1}
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(agent,'evaluate_splits',side_effect=[measured(1),measured(2,5),measured(4,6)]),patch.object(
                    agent,'choose_splits',side_effect=choose):
                r=agent.run('live',2,Path(temp)/'run.json')
        self.assertEqual(len(seen[0]),1)
        self.assertEqual(seen[1][1]['splits'],2)
        self.assertEqual(seen[1][1]['shapes']['R06']['wall_us'],5)
        self.assertAlmostEqual(seen[1][1]['score'],0.8)
        self.assertEqual(r['budget_used'],2)
        self.assertEqual(r['best_valid'],dict(splits=1,score=1.0))
        self.assertEqual(r['stop_reason'],'space_exhausted')
        self.assertFalse(r['formal_evidence'])

    def test_duplicate_consumes_slot_but_does_not_retime_and_is_feedback(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(agent,'evaluate_splits',side_effect=[measured(1),measured(2,5)]) as tool,patch.object(
                    agent,'choose_splits',side_effect=[(dict(splits=1,reason='repeat'),{}),(dict(splits=2,reason='test'),{})]) as model:
                r=agent.run('live',2,Path(temp)/'run.json')
            self.assertEqual(tool.call_count,2)
            self.assertEqual(r['budget_used'],2)
            self.assertEqual(model.call_args_list[1].args[0][1]['status'],'decision_error')

    def test_bad_baseline_prevents_model_call_and_existing_output_prevents_tools(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'run.json'
            with patch.object(agent,'evaluate_splits',return_value=measured(1,correct=False)),patch.object(
                    agent,'choose_splits',side_effect=AssertionError('model must not run')):
                r=agent.run('live',2,out)
            self.assertEqual(r['status'],'error')
            self.assertIsNone(r['best_valid'])
            with patch.object(agent,'evaluate_splits',side_effect=AssertionError('tool called')):
                with self.assertRaises(FileExistsError):agent.run('fixed',2,out)

    def test_score_requires_all_shapes_same_inputs_and_finite_times(self):
        for mutation in ('missing','nan','different_input','failure'):
            c=measured(2,3)
            if mutation=='missing':c['shapes'].pop('R08')
            elif mutation=='nan':c['shapes']['R08']['wall_us']=float('nan')
            elif mutation=='different_input':c['shapes']['R02']['input_sha256']='other'
            else:c['correct']=False
            with self.subTest(change=mutation):self.assertIsNone(agent.score(measured(1),c))

    def test_worker_uses_full_split_evaluator_and_rejects_failed_exit(self):
        with tempfile.TemporaryDirectory() as temp:
            def execute(command,**kwargs):
                self.assertEqual(command[command.index('-m')+1],'operator_bench.reduce_split_f32')
                self.assertEqual(command[command.index('--splits')+1],'4')
                self.assertEqual(command[command.index('--mode')+1],'benchmark')
                Path(command[command.index('--output')+1]).write_text('{"correct":true}')
                return subprocess.CompletedProcess(command,1,'','failure')
            with patch.object(agent.subprocess,'run',side_effect=execute) as tool:
                r=agent.evaluate_splits(4,Path(temp)/'candidate')
            self.assertEqual(tool.call_count,8)
            self.assertFalse(r['correct'])

    def test_model_receives_only_remaining_splits_and_actual_errors(self):
        response=dict(model='fixture',choices=[dict(finish_reason='stop',message=dict(content='{"splits":4,"reason":"try remaining"}'))])
        history=[measured(1),measured(2,5)]
        with patch.dict('os.environ',{'OPLAB_MODEL_PROVIDER':'openai_compatible'}),patch(
                'operator_bench.agent.urllib.request.urlopen',return_value=io.BytesIO(json.dumps(response).encode())) as http:
            decision,_=agent.choose_splits(history)
        prompt=json.loads(json.loads(http.call_args.args[0].data)['messages'][1]['content'])
        self.assertEqual(prompt['remaining_splits'],[4])
        self.assertEqual(prompt['history'][1]['shapes']['R06']['wall_us'],5)
        self.assertEqual(decision['splits'],4)


if __name__=='__main__':unittest.main()
