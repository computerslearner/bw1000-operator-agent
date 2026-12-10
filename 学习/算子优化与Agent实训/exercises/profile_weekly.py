"""Capture one current weekly task, shape and implementation per invocation.

Requires archived CPU inputs; never regenerates missing evidence or benchmarks
inside a profiler range. Historical profile_one and frozen Agent sources remain
independent. Multi-kernel tasks are captured in full, including reference casts.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from .profile_one import _capture
from operator_bench.advanced_f32_check import SHAPES, ATOL_RTOL, _inputs, _reference
from operator_bench.advanced_f32_reference import configure_cuda_precision

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results/learning/11_v2_f32'
TASKS = {
    'add_relu_f32': ('OP01', 'add-relu'),
    'softmax_f32': ('OP03', 'softmax'),
    'rmsnorm_f32': ('OP04', 'rmsnorm'),
    'layer_norm': ('OP05', 'layernorm'),
    'matmul_bias_silu': ('OP07', 'matmul-bias-silu'),
    'residual_rms_norm': ('OP08', 'residual-rmsnorm'),
}


def load_inputs(task, shape_id, seed, inputs_dir=None):
    if task not in TASKS or seed not in (2026, 2027):
        raise ValueError('requires a current weekly task and seed 2026/2027')
    if task == 'add_relu_f32':
        from operator_bench.basic_f32_check import SHAPES as sizes, _inputs as make
        if not 0 <= shape_id < len(sizes):
            raise ValueError('invalid Add+ReLU shape-id')
        expected = make(sizes[shape_id], seed, 'cpu')
        label = f'A{shape_id + 1:02d}'
    else:
        if not 0 <= shape_id < len(SHAPES[task]):
            raise ValueError('invalid weekly task shape-id')
        expected = _inputs(task, SHAPES[task][shape_id], seed, 'cpu')
        label = (('R01', 'R02', 'R04')[shape_id] if task == 'layer_norm' else
                 ('G01', 'G02', 'G06')[shape_id] if task == 'matmul_bias_silu' else
                 ('R01', 'R02', 'R06')[shape_id] if task == 'residual_rms_norm' else
                 f'R{shape_id + 1:02d}')
    directory = Path(inputs_dir) if inputs_dir else DATA / (TASKS[task][1] + '-inputs')
    path = directory / f'{label}-random-{seed}.pt'
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(saved, torch.Tensor):
        saved = (saved,)
    if not isinstance(saved, (tuple, list)) or len(saved) != len(expected):
        raise ValueError('archived parameter tuple does not match task')
    for actual, original in zip(saved, expected):
        if (not isinstance(actual, torch.Tensor) or actual.device.type != 'cpu' or
                actual.dtype != original.dtype or actual.shape != original.shape or
                not actual.is_contiguous() or
                not torch.equal(actual.view(torch.uint8), original.view(torch.uint8))):
            raise ValueError('archived bytes/layout differ from registered inputs')
    return tuple(saved), path, label


@torch.inference_mode()
@torch.autocast(device_type='cuda', enabled=False)
def capture(task, shape_id, variant, metadata, iterations=1, seed=2026, inputs_dir=None):
    output = Path(metadata)
    if output.exists():
        raise FileExistsError(f'cannot overwrite capture metadata: {output}')
    if variant not in ('candidate', 'reference') or iterations < 1:
        raise ValueError('requires candidate/reference and positive iterations')
    cpu_args, input_path, label = load_inputs(task, shape_id, seed, inputs_dir)
    settings = configure_cuda_precision()
    if task == 'add_relu_f32':
        from operator_bench.cuda import load_cuda
        module = load_cuda('exercises')
        entry = 'add_relu'
        reference = lambda *args: torch.relu(args[0] + args[1])
        atol, rtol = 1e-6, 1e-6
    else:
        from operator_bench.advanced_f32_cuda import load_advanced_f32_cuda
        module = load_advanced_f32_cuda('exercises')
        entry = task
        reference = lambda *args: _reference(task, args)
        atol, rtol = ATOL_RTOL[task]
    candidate = lambda *args: getattr(module, entry)(*args, 256)
    gpu_args = tuple(t.cuda() for t in cpu_args)
    expected = reference(*tuple(t.clone() for t in gpu_args))
    result = candidate(*gpu_args)
    if (result.dtype != expected.dtype or result.shape != expected.shape or
            result.device != expected.device or not result.is_contiguous() or
            not torch.isfinite(result).all()):
        raise AssertionError('profile candidate output violates interface')
    torch.testing.assert_close(result, expected, atol=atol, rtol=rtol)
    function = candidate if variant == 'candidate' else reference
    _capture(lambda: function(*gpu_args), f'oplab:{TASKS[task][0]}:{label}:{variant}',
             iterations, warmup=20)
    for actual, original in zip(gpu_args, cpu_args):
        if not torch.equal(actual.cpu().view(torch.uint8), original.view(torch.uint8)):
            raise AssertionError('profile workload modified an input')
    paths = ['exercises/profile_weekly.py', 'exercises/profile_one.py',
             'operator_bench/advanced_f32_check.py', 'operator_bench/advanced_f32_reference.py',
             'exercises/cuda_ops.cu' if task == 'add_relu_f32' else 'exercises/advanced_f32_cuda.cu',
             'operator_bench/cuda.py' if task == 'add_relu_f32' else 'operator_bench/advanced_f32_cuda.py']
    report = dict(status='provisional_pass', spec_version='weekly-v2.0',
                  task=task, task_id=TASKS[task][0], shape_id=label, variant=variant,
                  numeric_profile='F16-RND-v1' if cpu_args[0].dtype == torch.float16 else 'F32-v1',
                  shapes=[list(t.shape) for t in cpu_args], seed=seed, block=256,
                  iterations=iterations, warmup=20, input_file=str(input_path),
                  input_file_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
                  input_sha256=hashlib.sha256(b''.join(t.numpy().tobytes() for t in cpu_args)).hexdigest(),
                  precision_settings=settings, torch=torch.__version__, cuda=torch.version.cuda,
                  device=str(torch.cuda.get_device_properties(0)), atol=atol, rtol=rtol,
                  source_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths},
                  recorded_at=datetime.now(timezone.utc).isoformat(),
                  scope='whole normal callable; all kernels; profiler only, excluded from normal timing')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({k: report[k] for k in ('status', 'task', 'shape_id', 'variant', 'iterations')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=TASKS)
    parser.add_argument('--shape-id', required=True, type=int)
    parser.add_argument('--variant', required=True, choices=('candidate', 'reference'))
    parser.add_argument('--metadata', required=True)
    parser.add_argument('--iterations', type=int, default=1)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--inputs-dir')
    capture(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
