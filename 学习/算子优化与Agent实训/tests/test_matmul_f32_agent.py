import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from operator_bench import matmul_f32_agent as agent


def measured(bk, wall=10.0, correct=True):
    return dict(bk=bk, correct=correct, elapsed_seconds=1.0,
                shapes={f'G{i:02d}': dict(wall_us=wall, event_us=wall,
                                        input_sha256=f'input-{i}') for i in range(1, 9)})


class MatmulF32AgentTests(unittest.TestCase):
    def test_contract_is_fp32_single_bk_parameter_and_all_shapes(self):
        c = agent.contract()
        self.assertEqual(c['numeric_profile'], 'F32-v1')
        self.assertEqual(c['allowed_bks'], [16, 32])
        self.assertEqual(c['baseline_bk'], 16)
        self.assertEqual((c['bm'], c['bn'], c['block']), (16, 16, 256))
        self.assertEqual(len(c['shapes']), 8)
        self.assertEqual(c['score_shapes'], ['G06', 'G07'])
        self.assertEqual(c['tolerance_status'], 'provisional')

    def test_only_bk_and_nonempty_reason_are_accepted(self):
        self.assertEqual(agent.validate_bk({'bk': 32, 'reason': 'less synchronization'})['bk'], 32)
        for bad in [dict(bk=True, reason='x'), dict(bk='32', reason='x'), dict(bk=64, reason='x'),
                    dict(bk=32), dict(bk=32, reason=''), dict(bk=32, reason=1),
                    dict(bk=32, reason='x', command='anything'), dict(bk=32, reason='x', block=128)]:
            with self.subTest(value=bad), self.assertRaises(ValueError): agent.validate_bk(bad)

    def test_score_requires_full_coverage_positive_times_and_identical_inputs(self):
        self.assertAlmostEqual(agent.score(measured(16), measured(32, 8.0)), 1.25)
        for change in ('failure', 'missing', 'different_input', 'nan', 'zero'):
            candidate = measured(32, 8.0)
            if change == 'failure': candidate['correct'] = False
            elif change == 'missing': candidate['shapes'].pop('G08')
            elif change == 'different_input': candidate['shapes']['G01']['input_sha256'] = 'other'
            elif change == 'nan': candidate['shapes']['G08']['wall_us'] = float('nan')
            else: candidate['shapes']['G06']['wall_us'] = 0
            with self.subTest(change=change): self.assertIsNone(agent.score(measured(16), candidate))

    def test_live_sees_new_baseline_and_stops_after_only_remaining_candidate(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)/'run.json'
            def choose(history):
                self.assertEqual(history[0]['bk'], 16)
                self.assertIn('G07', history[0]['shapes'])
                return dict(bk=32, reason='test'), {'model': 'fixture', 'request_seconds': 0.1}
            with patch.object(agent, 'evaluate_bk', side_effect=[measured(16), measured(32, 8)]), patch.object(
                    agent, 'choose_bk', side_effect=choose) as model:
                r = agent.run('live', 2, output)
            self.assertEqual(model.call_count, 1)
            self.assertEqual(r['budget_used'], 1)
            self.assertEqual(r['stop_reason'], 'space_exhausted')
            self.assertEqual(r['best_valid']['bk'], 32)
            self.assertEqual(r['best_valid']['score'], 1.25)
            self.assertFalse(r['formal_evidence'])
            self.assertEqual(json.loads(output.read_text(encoding='utf-8'))['best_valid'], r['best_valid'])

    def test_duplicate_or_failed_candidate_cannot_replace_baseline(self):
        for decision in (dict(bk=16, reason='repeat'), dict(bk=32, reason='test')):
            with tempfile.TemporaryDirectory() as temp:
                with patch.object(agent, 'evaluate_bk', side_effect=[measured(16), measured(32, correct=False)]) as tool, patch.object(
                        agent, 'choose_bk', return_value=(decision, {})):
                    r = agent.run('live', 1, Path(temp)/'run.json')
                self.assertEqual(r['budget_used'], 1)
                self.assertEqual(r['best_valid']['bk'], 16)
                self.assertEqual(tool.call_count, 1 if decision['bk'] == 16 else 2)

    def test_rejects_invalid_budget_and_existing_output_before_tools(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)/'run.json'; output.write_text('original')
            with patch.object(agent, 'evaluate_bk', side_effect=AssertionError('tool called')):
                with self.assertRaises(FileExistsError): agent.run('fixed', 1, output)
                with self.assertRaises(ValueError): agent.run('fixed', 3, Path(temp)/'other.json')
            self.assertEqual(output.read_text(), 'original')

    def test_worker_uses_new_evaluator_all_shapes_and_rejects_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as temp:
            def execute(command, **kwargs):
                self.assertEqual(command[command.index('-m')+1], 'operator_bench.benchmark_f32')
                self.assertEqual(command[command.index('--task')+1], 'matmul_f32_row_bk32')
                self.assertEqual(command[command.index('--block')+1], '256')
                self.assertEqual(command[command.index('--rounds')+1], '3')
                out = Path(command[command.index('--output')+1])
                out.write_text(json.dumps(dict(correct=True, wall_group_mean_us=1)), encoding='utf-8')
                return subprocess.CompletedProcess(command, 1, '', 'compile failed')
            with patch.object(agent.subprocess, 'run', side_effect=execute) as tool:
                r = agent.evaluate_bk(32, Path(temp)/'candidate')
            self.assertFalse(r['correct'])
            self.assertEqual(len(r['shapes']), 8)
            self.assertEqual(tool.call_count, 8)

    def test_prompt_contains_fp32_contract_baseline_feedback_and_bk_schema(self):
        response = {'model': 'fixture', 'choices': [{'finish_reason': 'stop',
                    'message': {'content': '{"bk":32,"reason":"reduce barriers"}'}}]}
        with patch.dict('os.environ', {'OPLAB_MODEL_PROVIDER': 'openai_compatible'}), patch(
                'operator_bench.agent.urllib.request.urlopen',
                return_value=io.BytesIO(json.dumps(response).encode())) as http:
            decision, _ = agent.choose_bk([measured(16)])
        body = json.loads(http.call_args.args[0].data)
        prompt = json.loads(body['messages'][1]['content'])
        self.assertEqual(prompt['contract']['numeric_profile'], 'F32-v1')
        self.assertEqual(prompt['remaining_bks'], [32])
        self.assertIn('G06', prompt['history'][0]['shapes'])
        self.assertEqual(prompt['response_schema']['properties']['bk']['enum'], [16, 32])
        self.assertEqual(decision['bk'], 32)


if __name__ == '__main__': unittest.main()
