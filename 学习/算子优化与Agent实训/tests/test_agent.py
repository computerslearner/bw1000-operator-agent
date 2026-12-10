import unittest
import json
import io
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from operator_bench import agent as agent_module
from operator_bench.agent import ask_model, evaluate_tool, run, validate_decision


class DecisionTests(unittest.TestCase):
    def test_only_reviewed_launch_choices_are_accepted(self):
        for value in [dict(block=0), dict(block='256'), dict(block=True), [], dict(block=2048)]:
            with self.assertRaises(ValueError):
                validate_decision(value)

    def test_shell_text_does_not_become_an_action(self):
        value = validate_decision(dict(block=128, reason='rm -rf /', command='evil'))
        self.assertEqual(value, {'block': 128, 'reason': 'rm -rf /'})

    def test_nonzero_process_cannot_supply_a_winning_report(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'report.json'
            def failed_process(*args, **kwargs):
                output.write_text(json.dumps({'status': 'ok', 'correct': True, 'latency_ms': 0.01}))
                return subprocess.CompletedProcess([], 1, '', 'failure')
            with patch('operator_bench.agent.subprocess.run', side_effect=failed_process):
                report = evaluate_tool(128, 'relu', 33, 'solutions', output)
            self.assertFalse(report['correct'])
            self.assertEqual(report['status'], 'error')

    def test_qwen_request_closes_thinking_and_carries_tool_feedback(self):
        response = {'response': '{"block":128,"reason":"try another block"}'}
        history = [dict(block=256, status='ok', correct=True, latency_ms=2)]
        with patch.dict('os.environ', {'OPLAB_MODEL_PROVIDER': 'qwen3_raw'}), patch(
                'operator_bench.agent.urllib.request.urlopen', return_value=io.BytesIO(json.dumps(response).encode())) as http:
            decision, record = ask_model(history, 'relu', 33)
        request = json.loads(http.call_args.args[0].data)
        self.assertEqual(decision['block'], 128)
        self.assertTrue(request['raw'])
        self.assertTrue(request['prompt'].endswith('<think>\n\n</think>\n\n'))
        self.assertIn('"latency_ms": 2', request['prompt'])
        self.assertEqual(request['options']['num_ctx'], 2048)
        self.assertEqual(record['response'], response)

    def test_openai_chat_uses_bearer_key_without_recording_it(self):
        response = {'choices': [{'message': {'content': '{"block":128,"reason":"try another block"}'}}]}
        with patch.dict('os.environ', {
                'OPLAB_MODEL_PROVIDER': 'openai_chat',
                'OPLAB_MODEL_API_KEY': 'test-secret',
                'OPLAB_MODEL': 'gpt-6.1-sol',
                'OPLAB_MODEL_URL': 'https://example.invalid/v1/chat/completions',
            }), patch('operator_bench.agent.urllib.request.urlopen',
                      return_value=io.BytesIO(json.dumps(response).encode())) as http:
            decision, record = ask_model([], 'relu', 33)
        request = http.call_args.args[0]
        self.assertEqual(decision['block'], 128)
        self.assertEqual(request.get_header('Authorization'), 'Bearer test-secret')
        self.assertNotIn('test-secret', json.dumps(record))
        body = json.loads(request.data)
        self.assertEqual(body['model'], 'gpt-6.1-sol')
        self.assertEqual(body['response_format']['type'], 'json_schema')
        self.assertFalse(body['response_format']['json_schema']['schema']['additionalProperties'])
        self.assertEqual(body['max_completion_tokens'], 96)
        self.assertNotIn('temperature', body)

    def test_student_policy_stops_without_losing_the_best_report(self):
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(budget=3, output=str(Path(temp) / 'agent.json'), mode='student',
                                   target='solutions', task='relu', n=33)
            policy = SimpleNamespace(decide=lambda history, left: None if history else dict(block=64, reason='first'))
            with patch.object(agent_module.importlib, 'import_module', return_value=policy), patch.object(
                    agent_module, 'evaluate_tool', return_value=dict(status='ok', correct=True, latency_ms=1)):
                result = run(args)
            self.assertEqual(len(result['reports']), 1)
            self.assertEqual(result['best']['block'], 64)
            self.assertFalse(result['model_decisions'])
            self.assertEqual(json.loads(Path(args.output).read_text())['best']['block'], 64)


class CompatibleModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.config_path = Path(self.temp.name) / 'model.json'
        self.config_path.write_text(json.dumps(dict(
            provider='openai_compatible', url='http://example.invalid/v1/chat/completions',
            model='Qwen3.8-Flash-Next', auth_required=False, max_tokens=1024,
            temperature=0.7, chat_template_kwargs={'enable_thinking': False})), encoding='utf-8')
        self.env = patch.dict('os.environ', {
            'OPLAB_MODEL_CONFIG': str(self.config_path),
            'OPENAI_API_KEY': 'unrelated-key-must-not-be-sent',
        }, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def response(self, content='{"block":128,"reason":"next allowed block"}', finish='stop'):
        return dict(model='Qwen3.8-Flash-Next', choices=[dict(
            finish_reason=finish, message={'content': content})], usage={'total_tokens': 42})

    def test_compatible_payload_matches_service_and_preserves_real_feedback(self):
        raw = self.response()
        with patch.object(agent_module.urllib.request, 'urlopen',
                          return_value=io.BytesIO(json.dumps(raw).encode())) as http:
            decision, record = ask_model([dict(block=256, correct=True, status='ok', latency_ms=0.02)],
                                         'relu', 1003)
        request = http.call_args.args[0]
        body = json.loads(request.data)
        self.assertEqual(request.full_url, 'http://example.invalid/v1/chat/completions')
        self.assertIsNone(request.get_header('Authorization'))
        self.assertEqual(body['model'], 'Qwen3.8-Flash-Next')
        self.assertEqual(body['max_tokens'], 1024)
        self.assertEqual(body['temperature'], 0.7)
        self.assertEqual(body['chat_template_kwargs'], {'enable_thinking': False})
        self.assertFalse(body['stream'])
        self.assertTrue({'response_format', 'options', 'max_completion_tokens'}.isdisjoint(body))
        prompt = json.loads(body['messages'][1]['content'])
        self.assertEqual(prompt['history'][0]['latency_ms'], 0.02)
        self.assertEqual(prompt['response_schema']['properties']['block']['enum'], agent_module.ALLOWED_BLOCKS)
        self.assertEqual(decision['block'], 128)
        self.assertEqual(record['response'], raw)
        self.assertEqual(record['reported_model'], raw['model'])
        self.assertGreaterEqual(record['request_seconds'], 0)
        self.assertNotIn('unrelated-key', json.dumps(record))

    def test_truncated_or_invalid_decision_keeps_raw_response_without_retry(self):
        for content, finish in [('{"block":128,"reason":"valid but truncated"}', 'length'),
                                ('not json', 'stop'), ('{"block":999,"reason":"invalid"}', 'stop'),
                                (None, 'stop')]:
            with self.subTest(content=content, finish=finish):
                raw = self.response(content, finish)
                with patch.object(agent_module.urllib.request, 'urlopen',
                                  return_value=io.BytesIO(json.dumps(raw).encode())) as http:
                    with self.assertRaises(ValueError) as caught:
                        ask_model([], 'relu', 1003)
                self.assertEqual(http.call_count, 1)
                self.assertEqual(caught.exception.model_record['response'], raw)

    def test_http_failure_preserves_request_and_status_without_retry(self):
        error = agent_module.urllib.error.HTTPError('http://example.invalid', 503, 'unavailable',
                                                   {}, io.BytesIO(b'{"error":"busy"}'))
        with patch.object(agent_module.urllib.request, 'urlopen', side_effect=error) as http:
            with self.assertRaises(RuntimeError) as caught:
                ask_model([], 'relu', 1003)
        self.assertEqual(http.call_count, 1)
        self.assertEqual(caught.exception.model_record['http_status'], 503)
        self.assertEqual(caught.exception.model_record['request']['model'], 'Qwen3.8-Flash-Next')

    def test_model_check_records_decision_but_never_calls_gpu_or_overwrites_evidence(self):
        output = Path(self.temp.name) / 'check.json'
        with patch.object(agent_module, 'evaluate_tool', side_effect=AssertionError('GPU was invoked')), patch.object(
                agent_module.urllib.request, 'urlopen',
                return_value=io.BytesIO(json.dumps(self.response()).encode())) as http:
            result = agent_module.check_model(output, task='relu', n=1003)
            self.assertEqual(result['status'], 'ok')
            self.assertEqual(result['model_call_count'], 1)
            self.assertFalse(result['performance_evaluated'])
            self.assertEqual(result['decision']['block'], 128)
            self.assertEqual(json.loads(output.read_text(encoding='utf-8')), result)
            with self.assertRaises(FileExistsError):
                agent_module.check_model(output, task='relu', n=1003)
        self.assertEqual(http.call_count, 1)

    def test_model_check_saves_failed_raw_reply(self):
        output = Path(self.temp.name) / 'failed.json'
        with patch.object(agent_module.urllib.request, 'urlopen',
                          return_value=io.BytesIO(json.dumps(self.response('bad json')).encode())):
            result = agent_module.check_model(output, task='relu', n=1003)
        self.assertEqual(result['status'], 'error')
        self.assertEqual(result['model_record']['response']['choices'][0]['message']['content'], 'bad json')


if __name__ == '__main__':
    unittest.main()
