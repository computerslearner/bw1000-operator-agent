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


if __name__ == '__main__':
    unittest.main()
