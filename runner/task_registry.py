"""Trusted executable tasks and their contract, source and worker bindings."""
import importlib
import json
from dataclasses import dataclass

from runner.contract import ROOT, TASK_ID, hash_files, load_task


@dataclass(frozen=True)
class TaskAdapter:
    key: str
    task_id: str
    default_source: str
    module: str = None

    @property
    def directory(self):
        return ROOT / 'tasks' / self.key

    @property
    def task(self):
        if self.module is None:
            return None
        task = importlib.import_module(self.module).TASK
        if task.key != self.key or task.task_id != self.task_id:
            raise ValueError('adapter metadata differs from the registered task')
        return task

    @property
    def metadata(self):
        if self.module is None:
            return {'task_id': self.task_id}
        task = self.task
        return {'task_id': self.task_id, 'task_key': self.key,
                'spec_version': task.spec_version, 'numeric_profile': task.numeric_profile}

    def load_contract(self, scope='dcu'):
        if scope not in ('dcu', 'all'):
            raise ValueError('scope must be dcu or all')
        if self.module is None:
            return load_task()
        from runner.weekly import load_contract
        return load_contract(self.task, scope)

    def validate_request(self, request):
        if request.get('task_key', TASK_ID) != self.key:
            raise ValueError('worker request differs from the registered task')
        self.load_contract(request.get('scope', 'dcu'))
        contract_hash = hash_files([p for p in self.directory.iterdir() if p.is_file()])
        if request.get('task_hash') != contract_hash:
            raise ValueError('task contract changed or request is bound to another task')

    def run_request(self, request_path):
        request = json.loads(request_path.read_text())
        self.validate_request(request)
        if self.module is None:
            from runner.worker import run_legacy
            return run_legacy(request_path)
        from runner.weekly import run_request
        return run_request(self.task, request_path)

    def describe(self):
        task = self.task
        return {'task_key': self.key, **self.metadata,
                'default_source': self.default_source,
                'contract_path': str(self.directory.relative_to(ROOT)),
                'inputs': list(task.input_names) if task else ['a', 'b'],
                'shape_axes': list(task.dimensions) if task else ['N'],
                'output': 'row_sum_keepdim' if task and task.row_output else 'input_shape',
                'dtype': task.input_dtype if task else 'float32', 'scopes': ['dcu', 'all'],
                'execution': 'weekly-f32' if task else 'legacy-add-relu'}


_ADAPTERS = {adapter.key: adapter for adapter in (
    TaskAdapter(TASK_ID, TASK_ID, 'kernels/hcu/add_relu_fp32.py'),
    TaskAdapter('op01_f32_weekly_v2', 'OP01', 'kernels/hcu/add_relu_fp32.py',
                'runner.weekly_op01'),
    TaskAdapter('op02_f32_weekly_v2', 'OP02', 'kernels/hcu/reduce_sum_fp32.py',
                'runner.weekly_op02'),
    TaskAdapter('add_relu_fp16_v1', 'AddReLU-FP16', 'kernels/hcu/add_relu_fp16.py',
                'tasks.add_relu_fp16_v1.reference'),
    TaskAdapter('reduce_sum_v1', 'ReduceSum-FP16', 'kernels/hcu/reduce_sum_fp16.py',
                'tasks.reduce_sum_v1.reference'),
    TaskAdapter('softmax_v1', 'Softmax-FP16', 'kernels/hcu/softmax_fp16.py',
                'tasks.softmax_v1.reference'),
    TaskAdapter('rmsnorm_v1', 'RMSNorm-FP16', 'kernels/hcu/rmsnorm_fp16.py',
                'tasks.rmsnorm_v1.reference'),
    TaskAdapter('layernorm_compat_v1', 'LayerNorm-FP16-dev', 'kernels/hcu/layernorm_fp16.py',
                'tasks.layernorm_compat_v1.reference'),
    TaskAdapter('matmul_v1', 'MatMul-FP16', 'kernels/hcu/matmul_fp16.py',
                'tasks.matmul_v1.reference'),
    TaskAdapter('residual_rmsnorm_v1', 'ResidualRMSNorm-FP16', 'kernels/hcu/residual_rmsnorm_fp16.py',
                'tasks.residual_rmsnorm_v1.reference'),
    TaskAdapter('matmul_bias_silu_v1', 'MatMulBiasSiLU-FP16', 'kernels/hcu/matmul_bias_silu_fp16.py',
                'tasks.matmul_bias_silu_v1.reference'),
)}


def registered_task_keys():
    return tuple(_ADAPTERS)


def get_task_adapter(task_key):
    if not isinstance(task_key, str) or task_key not in _ADAPTERS:
        raise ValueError('unregistered evaluation task')
    adapter = _ADAPTERS[task_key]
    catalog = json.loads((ROOT / 'tasks/task_catalog.json').read_text())
    records = [row for row in catalog['tasks'] if row.get('task_id') == task_key]
    if len(records) != 1:
        raise ValueError('task must have exactly one catalog entry')
    record = records[0]
    if record.get('status') not in ('development_ready', 'provisional_implemented'):
        raise ValueError('task is not executable')
    if record.get('path') != 'tasks/' + task_key:
        raise ValueError('catalog path differs from the registered task')
    if not adapter.directory.resolve().is_relative_to((ROOT / 'tasks').resolve()):
        raise ValueError('task directory escapes the registered task root')
    return adapter
