"""第 3/5 课：固定规则的正确性检查与两种计时，返回真实报告。"""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
import torch
from .cuda import load_cuda, ROOT
from .check import check
from .advanced_cuda import load_advanced_cuda


MATMUL_TASKS = ('matmul', 'matmul_tiled')
SOFTMAX_TASKS = ('softmax', 'softmax_warp')
RMSNORM_TASKS = ('rmsnorm', 'rmsnorm_warp')


def measure(fn, *, warmup=10, repeats=50, groups=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    event_ms, call_ms = [], []
    for _ in range(groups):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        wall_start = time.perf_counter()
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        end.synchronize()
        call_ms.append((time.perf_counter() - wall_start) * 1000 / repeats)
        event_ms.append(start.elapsed_time(end) / repeats)
    return dict(latency_ms=statistics.median(call_ms), wall_groups_ms=call_ms,
                event_ms=statistics.median(event_ms), event_groups_ms=event_ms,
                repeats=repeats, groups=groups, warmup=warmup)


@torch.inference_mode()
def evaluate(task='relu', block=256, n=1048576, rows=128, target='solutions',
             m=128, k=256, out_n=128, tile=0, timing_metric='wall'):
    if task not in ('relu', 'reduce_sum', 'reduce_sum_warp', 'add_relu', 'reduce_sum_serial',
                    *SOFTMAX_TASKS, *RMSNORM_TASKS, *MATMUL_TASKS):
        raise ValueError('未知任务')
    if block not in (32, 64, 128, 256, 512, 1024) or n < 1 or rows < 1 or m < 1 or k < 1 or out_n < 1:
        raise ValueError('非法形状或 block')
    if timing_metric not in ('wall', 'event'):
        raise ValueError('timing_metric 必须为 wall 或 event')
    torch.manual_seed(17)
    compile_start = time.perf_counter()
    advanced = task in (*SOFTMAX_TASKS, *RMSNORM_TASKS, *MATMUL_TASKS)
    module = load_advanced_cuda(target) if advanced else load_cuda(target)
    compile_seconds = time.perf_counter() - compile_start
    validation = check(target=target, device='cuda', task=task, block=block, tile=tile)
    torch.manual_seed(17)
    if task in (*SOFTMAX_TASKS, *RMSNORM_TASKS):
        x = torch.randn((rows, n), device='cuda', dtype=torch.float16)
        b = torch.randn((n,), device='cuda', dtype=torch.float16) if task in RMSNORM_TASKS else None
    elif task in MATMUL_TASKS:
        x = torch.randn((m, k), device='cuda', dtype=torch.float16)
        b = torch.randn((k, out_n), device='cuda', dtype=torch.float16)
    else:
        x = torch.randn((rows, n) if task.startswith('reduce_sum') else (n,), device='cuda')
        b = torch.randn_like(x)
    before = x.clone()
    b_before = b.clone() if b is not None else None
    if task.startswith('reduce_sum'):
        reference = lambda: torch.sum(x, dim=-1, keepdim=True)
        candidate = lambda: getattr(module, task)(x, block)
    elif task == 'add_relu':
        reference = lambda: torch.relu(x + b)
        candidate = lambda: module.add_relu(x, b, block)
    elif task in SOFTMAX_TASKS:
        reference = lambda: torch.softmax(x.float(), dim=-1).to(torch.float16)
        candidate = lambda: getattr(module, task)(x, block)
    elif task in RMSNORM_TASKS:
        reference = lambda: torch.nn.functional.rms_norm(x.float(), (n,), b.float(), eps=1e-5).to(torch.float16)
        candidate = lambda: getattr(module, task)(x, b, block)
    elif task in MATMUL_TASKS:
        reference = lambda: (x.float() @ b.float()).to(torch.float16)
        if task == 'matmul_tiled':
            candidate = lambda: module.matmul_tiled(x, b, block, tile)
        else:
            candidate = lambda: module.matmul(x, b, block)
    else:
        reference = lambda: torch.relu(x)
        candidate = lambda: module.relu(x, block)
    expected, result = reference(), candidate()
    torch.cuda.synchronize()
    assert result.shape == expected.shape and result.dtype == expected.dtype
    complex_task = task in (*SOFTMAX_TASKS, *RMSNORM_TASKS, *MATMUL_TASKS)
    matmul_task = task in MATMUL_TASKS
    torch.testing.assert_close(result, expected,
                               rtol=2e-2 if matmul_task else (5e-3 if complex_task else (1e-4 if task.startswith('reduce_sum') else 1e-5)),
                               atol=2e-2 if matmul_task else (5e-3 if complex_task else (1e-3 if task.startswith('reduce_sum') else 1e-6)))
    assert torch.equal(x, before), '输入被修改'
    if b is not None:
        assert torch.equal(b, b_before), '第二个输入被修改'
    torch.testing.assert_close(candidate(), result, rtol=0, atol=0)
    candidate_time, reference_time = measure(candidate), measure(reference)
    metric_key = 'event_ms' if timing_metric == 'event' else 'latency_ms'
    source = ROOT / target / ('advanced_cuda.cu' if advanced else 'cuda_ops.cu')
    return dict(status='ok', correct=True, backend='nvidia_cuda', task=task,
                shape=list(x.shape), block=block, target=target,
                latency_ms=candidate_time[metric_key],
                speedup=reference_time[metric_key] / candidate_time[metric_key],
                timing_metric=timing_metric, tile=tile, input_seed=17,
                shape_b=list(b.shape) if b is not None else None,
                output_shape=list(result.shape),
                reference_expression=(
                    '(x.float() @ b.float()).to(torch.float16)' if matmul_task else
                    'torch.softmax(x.float(), dim=-1).to(torch.float16)' if task in SOFTMAX_TASKS else
                    'torch.nn.functional.rms_norm(x.float(), (n,), b.float(), eps=1e-5).to(torch.float16)' if task in RMSNORM_TASKS else
                    task
                ),
                candidate_timing=candidate_time, reference_timing=reference_time,
                compile_or_load_seconds=compile_seconds,
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                validation=validation,
                torch=torch.__version__, cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(),
                timing_scope='normal call incl output allocation; wall sync average',
                note='共享服务器开发测量，不作为正式性能验收；event 与 wall 分别记录')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['relu', 'reduce_sum', 'reduce_sum_warp', 'reduce_sum_serial', 'add_relu',
                                           'softmax', 'softmax_warp', 'rmsnorm', 'rmsnorm_warp',
                                           'matmul', 'matmul_tiled'], default='relu')
    parser.add_argument('--block', type=int, default=256)
    parser.add_argument('--tile', type=int, default=0)
    parser.add_argument('--timing-metric', choices=['wall', 'event'], default='wall')
    parser.add_argument('--n', type=int, default=1048576)
    parser.add_argument('--rows', type=int, default=128)
    parser.add_argument('--m', type=int, default=128)
    parser.add_argument('--k', type=int, default=256)
    parser.add_argument('--out-n', type=int, default=128)
    parser.add_argument('--target', choices=['solutions', 'exercises'], default='exercises')
    parser.add_argument('--output', required=True)
    args = vars(parser.parse_args())
    output = Path(args.pop('output'))
    try:
        report = evaluate(**args)
        code = 0
    except Exception as error:
        report = dict(status='error', correct=False, error=str(error), **args)
        code = 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))
    raise SystemExit(code)


if __name__ == '__main__':
    main()
