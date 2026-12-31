import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from runner.contract import ROOT, evaluation_task
from runner.task_registry import get_task_adapter, registered_task_keys
from runner.weekly import check_call, make_timed_calls


class TaskRegistryTests(unittest.TestCase):
    def test_only_executable_tasks_are_exposed(self):
        self.assertTrue({
            'add_relu_fp32_v1', 'op01_f32_weekly_v2', 'op02_f32_weekly_v2',
            'add_relu_fp16_v1', 'reduce_sum_v1', 'softmax_v1', 'rmsnorm_v1',
            'layernorm_compat_v1', 'matmul_v1', 'residual_rmsnorm_v1', 'matmul_bias_silu_v1',
            'silu_fp16_dev_v1'}.issubset(registered_task_keys()))
        for key in ('../unregistered', 'unregistered', '', None):
            with self.subTest(key=key), self.assertRaises(ValueError):
                get_task_adapter(key)

    def test_registered_defaults_and_signatures_match_task_semantics(self):
        add = get_task_adapter('op01_f32_weekly_v2')
        reduce = get_task_adapter('op02_f32_weekly_v2')
        self.assertEqual(add.default_source, 'kernels/hcu/add_relu_fp32.py')
        self.assertEqual(reduce.default_source, 'kernels/hcu/reduce_sum_fp32.py')
        self.assertEqual(add.describe()['inputs'], ['a', 'b'])
        self.assertEqual(reduce.describe()['inputs'], ['x'])
        self.assertEqual(add.describe()['shape_axes'], ['N'])
        self.assertEqual(reduce.describe()['shape_axes'], ['M', 'N'])
        self.assertEqual(add.metadata['task_id'], 'OP01')
        self.assertEqual(reduce.metadata['task_id'], 'OP02')

    def test_contracts_and_compatibility_entries_preserve_distinct_versions(self):
        from runner.weekly_op01 import TASK as add_task, load_contract as add_load
        from runner.weekly_op02 import TASK as reduce_task, load_contract as reduce_load
        for key, task, load in [('op01_f32_weekly_v2', add_task, add_load),
                                ('op02_f32_weekly_v2', reduce_task, reduce_load)]:
            adapter = get_task_adapter(key)
            self.assertIs(adapter.task, task)
            rows, policy, directory, metadata = evaluation_task(key, 'all')
            self.assertEqual((rows, policy), load('all'))
            self.assertEqual(directory, task.directory)
            self.assertEqual(metadata, adapter.metadata)
        self.assertEqual(len(evaluation_task('add_relu_fp32_v1')[0]), 24)
        for key in registered_task_keys():
            with self.subTest(key=key), self.assertRaises(ValueError):
                get_task_adapter(key).load_contract('final')

    def test_request_is_bound_to_task_hash_before_worker_execution(self):
        add = get_task_adapter('op01_f32_weekly_v2')
        reduce = get_task_adapter('op02_f32_weekly_v2')
        # The worker consumes portable task identities, while the historical
        # hash_files helper intentionally preserves OS-specific separators.
        def weekly_hash(adapter):
            digest = hashlib.sha256()
            for name in ("cases.json", "eval_config.json", "reference.py", "tolerance_record.json"):
                digest.update(f"tasks/{adapter.key}/{name}".encode("utf-8"))
                digest.update((adapter.directory / name).read_bytes())
            return digest.hexdigest()

        add_hash = weekly_hash(add)
        reduce_hash = weekly_hash(reduce)
        self.assertEqual(reduce_hash, reduce.contract_hash())
        add.validate_request({'task_key': add.key, 'scope': 'all', 'task_hash': add_hash})
        for request in ({'task_key': reduce.key, 'scope': 'all', 'task_hash': add_hash},
                        {'task_key': add.key, 'scope': 'all', 'task_hash': reduce_hash},
                        {'task_key': add.key, 'scope': 'final', 'task_hash': add_hash}):
            with self.subTest(request=request), self.assertRaises(ValueError):
                add.validate_request(request)

    def test_unknown_worker_task_cannot_fall_through_to_legacy(self):
        from runner import worker
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = root / 'reports/evaluations/run'
            run.mkdir(parents=True)
            request = run / 'request.json'
            request.write_text(json.dumps({'task_key': 'unregistered'}))
            with patch.object(worker, 'ROOT', root), self.assertRaises(ValueError):
                worker.run(request)
            self.assertFalse((run / 'worker_result.json').exists())

    def test_both_signatures_allocate_fresh_outputs_and_detect_bad_results(self):
        for key in ('op01_f32_weekly_v2', 'op02_f32_weekly_v2'):
            with self.subTest(key=key):
                adapter = get_task_adapter(key)
                task = adapter.task
                row = {'N': 33} if len(task.dimensions) == 1 else {'M': 3, 'N': 33}
                shape = tuple(row[axis] for axis in task.dimensions)
                inputs = tuple(torch.ones(shape) for _ in task.input_names)
                def kernel(*values):
                    values[-1].copy_(task.reference.reference(*values[:-1]))
                reference, candidate = make_timed_calls(
                    task, {task.shape_key(row): kernel}, row, inputs)
                first = candidate()
                first_copy = first.clone()
                for value in inputs:
                    value.mul_(2)
                second = candidate()
                torch.testing.assert_close(second, reference())
                self.assertTrue(torch.equal(first, first_copy))
                self.assertNotEqual(first.data_ptr(), second.data_ptr())
                failed = check_call(task, lambda *values: torch.zeros_like(reference()),
                                    inputs, atol=task.atol, rtol=task.rtol)
                self.assertEqual(failed['status'], 'numeric_fail')


if __name__ == '__main__':
    unittest.main()
