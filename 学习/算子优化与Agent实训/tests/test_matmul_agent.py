"""联合搜索必须传递 tile、保留真实反馈并检查 replay 的实验条件。"""
import io
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from exercises.agent import decide_matmul
from operator_bench import agent


class MatmulAgentTests(unittest.TestCase):
    def test_decision_requires_a_legal_tile_and_uses_all_threads(self):
        self.assertEqual(agent.validate_decision(
            {'tile': 32, 'block': 128, 'reason': 'reuse'}, 'matmul_tiled')['tile'], 32)
        for value in ({'tile': 8, 'block': 128}, {'tile': True, 'block': 64},
                      {'tile': 24, 'block': 128}, {'block': 256}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                agent.validate_decision(value, 'matmul_tiled')

    def test_student_distinguishes_pairs_with_the_same_block(self):
        reports = []
        while True:
            decision = decide_matmul(reports, 20)
            if decision is None:
                break
            agent.validate_decision(decision, 'matmul_tiled')
            reports.append(decision)
        pairs = {(r['tile'], r['block']) for r in reports}
        self.assertEqual(len(pairs), 8)
        self.assertIn((16, 64), pairs)
        self.assertIn((32, 64), pairs)

    def test_model_receives_joint_space_shape_and_event_feedback(self):
        response = {'choices': [{'message': {'content':
                    '{"tile":32,"block":128,"reason":"try reuse"}'}}]}
        history = [{'tile': 16, 'block': 256, 'status': 'ok', 'correct': True,
                    'latency_ms': 0.02, 'candidate_timing': {'event_ms': 0.02}}]
        with patch.dict('os.environ', {'OPLAB_MODEL_PROVIDER': 'openai_chat',
                                       'OPLAB_MODEL_API_KEY': 'test-key'}), patch(
                'operator_bench.agent.urllib.request.urlopen',
                return_value=io.BytesIO(json.dumps(response).encode())) as http:
            decision, record = agent.ask_model(
                history, 'matmul_tiled', 1048576,
                {'m': 128, 'k': 1024, 'out_n': 128}, timing_metric='event')
        body = json.loads(http.call_args.args[0].data)
        prompt = json.loads(body['messages'][1]['content'])
        self.assertEqual(decision['tile'], 32)
        self.assertEqual(prompt['shape']['k'], 1024)
        self.assertEqual(prompt['timing_metric'], 'event')
        self.assertEqual(prompt['history'][0]['tile'], 16)
        self.assertEqual(len(prompt['allowed_configs']), 8)
        self.assertIn('tile', body['response_format']['json_schema']['schema']['required'])
        self.assertGreaterEqual(body['max_completion_tokens'], 2048)
        self.assertNotIn('test-key', json.dumps(record))

    def test_tool_passes_matrix_shape_tile_and_metric(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'report.json'

            def execute(command, **kwargs):
                self.assertIn('--tile', command)
                self.assertEqual(command[command.index('--tile') + 1], '32')
                self.assertEqual(command[command.index('--k') + 1], '1003')
                self.assertEqual(command[command.index('--timing-metric') + 1], 'event')
                output.write_text(json.dumps({'status': 'ok', 'correct': True,
                                               'latency_ms': 0.02}), encoding='utf-8')
                return subprocess.CompletedProcess(command, 0, '', '')

            with patch.object(agent.subprocess, 'run', side_effect=execute):
                report = agent.evaluate_tool(128, 'matmul_tiled', 1, 'exercises', output,
                                             m=7, k=1003, out_n=17, tile=32,
                                             timing_metric='event')
            self.assertTrue(report['correct'])

    def test_replay_rejects_a_different_matrix(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'live.json'
            source.write_text(json.dumps({'task': 'matmul_tiled', 'target': 'exercises',
                'shape': {'m': 128, 'k': 1024, 'out_n': 128},
                'timing_metric': 'event', 'input_seed': 17,
                'allowed_configs': agent.MATMUL_CONFIGS, 'reports': []}), encoding='utf-8')
            args = SimpleNamespace(budget=4, mode='replay', input=str(source),
                output=str(Path(temp) / 'replay.json'), target='exercises',
                task='matmul_tiled', n=1048576, m=128, k=1024, out_n=256,
                timing_metric='event')
            with self.assertRaisesRegex(ValueError, 'replay'):
                agent.run(args)

    def test_duplicate_live_choice_consumes_budget_without_retiming(self):
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(budget=2, mode='live', input=None,
                output=str(Path(temp) / 'live.json'), target='exercises',
                task='matmul_tiled', n=1048576, m=128, k=1024, out_n=128,
                timing_metric='event')
            with patch.object(agent, 'ask_model', return_value=(
                    {'tile': 16, 'block': 256, 'reason': 'test'}, {})), patch.object(
                    agent, 'evaluate_tool', return_value={
                        'status': 'ok', 'correct': True, 'latency_ms': 0.02}) as evaluate:
                result = agent.run(args)
            self.assertEqual(evaluate.call_count, 1)
            self.assertEqual(len(result['reports']), 2)
            self.assertEqual(result['reports'][1]['status'], 'error')
            self.assertEqual(result['best']['tile'], 16)

    def test_replay_keeps_live_measurements_without_running_tools(self):
        with tempfile.TemporaryDirectory() as temp:
            report = {'status': 'ok', 'correct': True, 'latency_ms': 0.02,
                      'tile': 16, 'block': 256}
            source = Path(temp) / 'live.json'
            source.write_text(json.dumps({'task': 'matmul_tiled', 'target': 'exercises',
                'shape': {'m': 128, 'k': 1024, 'out_n': 128},
                'timing_metric': 'event', 'input_seed': 17,
                'allowed_configs': agent.MATMUL_CONFIGS, 'reports': [report]}), encoding='utf-8')
            args = SimpleNamespace(budget=4, mode='replay', input=str(source),
                output=str(Path(temp) / 'replay.json'), target='exercises',
                task='matmul_tiled', n=1048576, m=128, k=1024, out_n=128,
                timing_metric='event')
            with patch.object(agent, 'evaluate_tool', side_effect=AssertionError('replay invoked GPU')):
                result = agent.run(args)
            self.assertEqual(result['reports'], [report])
            self.assertEqual(result['best'], report)


if __name__ == '__main__':
    unittest.main()
