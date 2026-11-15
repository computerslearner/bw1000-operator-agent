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
def evaluate(task='relu', block=256, n=1048576, rows=128, target='solutions'):
    if task not in ('relu', 'reduce_sum', 'add_relu', 'reduce_sum_serial'):
        raise ValueError('未知任务')
    if block not in (32, 64, 128, 256, 512, 1024) or n < 1 or rows < 1:
        raise ValueError('非法形状或 block')
    torch.manual_seed(17)
    compile_start = time.perf_counter()
    module = load_cuda(target)
    compile_seconds = time.perf_counter() - compile_start
    validation = check(target=target, device='cuda', task=task, block=block)
    x = torch.randn((rows, n) if task.startswith('reduce_sum') else (n,), device='cuda')
    b = torch.randn_like(x)
    before, b_before = x.clone(), b.clone()
    if task.startswith('reduce_sum'):
        reference = lambda: torch.sum(x, dim=-1, keepdim=True)
        candidate = lambda: getattr(module, task)(x, block)
    elif task == 'add_relu':
        reference = lambda: torch.relu(x + b)
        candidate = lambda: module.add_relu(x, b, block)
    else:
        reference = lambda: torch.relu(x)
        candidate = lambda: module.relu(x, block)
    expected, result = reference(), candidate()
    torch.cuda.synchronize()
    assert result.shape == expected.shape and result.dtype == expected.dtype
    torch.testing.assert_close(result, expected,
                               rtol=1e-4 if task.startswith('reduce_sum') else 1e-5,
                               atol=1e-3 if task.startswith('reduce_sum') else 1e-6)
    assert torch.equal(x, before) and torch.equal(b, b_before), '输入被修改'
    torch.testing.assert_close(candidate(), result, rtol=0, atol=0)
    candidate_time, reference_time = measure(candidate), measure(reference)
    source = ROOT / target / 'cuda_ops.cu'
    return dict(status='ok', correct=True, backend='nvidia_cuda', task=task,
                shape=list(x.shape), block=block, target=target,
                latency_ms=candidate_time['latency_ms'],
                speedup=reference_time['latency_ms'] / candidate_time['latency_ms'],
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
    parser.add_argument('--task', default='relu')
    parser.add_argument('--block', type=int, default=256)
    parser.add_argument('--n', type=int, default=1048576)
    parser.add_argument('--rows', type=int, default=128)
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
