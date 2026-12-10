"""Week 3 benchmark: CUDA Event only, with raw samples and median/p90."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

import torch

def percentile(values, q):
    if not values or not 0 <= q <= 1:
        raise ValueError('nonempty samples and 0 <= q <= 1 are required')
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * q
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    fraction = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * fraction


def validate(candidate, reference, x):
    before = x.clone()
    candidate_result = candidate()
    reference_result = reference()
    torch.cuda.synchronize()
    torch.testing.assert_close(candidate_result, reference_result, rtol=1e-5, atol=1e-6)
    assert candidate_result.shape == reference_result.shape
    assert candidate_result.dtype == reference_result.dtype
    assert torch.equal(x, before), 'benchmark input was modified'


def measure_event(fn, *, warmup, repeats, groups):
    samples = []
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    # Event底层资源会延迟初始化；在采样前创建、记录一次，再重复使用。
    for start, end in zip(starts, ends):
        start.record()
        end.record()
    ends[-1].synchronize()

    for group in range(1, groups + 1):
        torch.cuda.synchronize()
        for start, end in zip(starts, ends):
            start.record()
            fn()
            end.record()
        ends[-1].synchronize()
        for repeat, (start, end) in enumerate(zip(starts, ends), start=1):
            milliseconds = start.elapsed_time(end)
            if not math.isfinite(milliseconds) or milliseconds <= 0:
                raise RuntimeError('invalid Event reading; no performance report will be written')
            samples.append({
                'group': group,
                'repeat': repeat,
                'event_ms': milliseconds,
            })
    return samples


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--block', type=int, default=256)
    parser.add_argument('--sizes', type=int, nargs='+', default=[1024, 65536, 1048576])
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=50)
    parser.add_argument('--groups', type=int, default=5)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--json', required=True)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats <= 0 or args.groups <= 0:
        raise ValueError('warmup >= 0, repeats > 0, groups > 0 are required')
    if any(n <= 0 for n in args.sizes) or len(set(args.sizes)) != len(args.sizes):
        raise ValueError('sizes must contain distinct positive lengths')
    if args.block < 32 or args.block > 1024 or args.block & (args.block - 1):
        raise ValueError('block must be a power of two in 32..1024')
    csv_path = Path(args.csv).resolve()
    json_path = Path(args.json).resolve()
    if csv_path == json_path or csv_path.exists() or json_path.exists():
        raise FileExistsError('use distinct new CSV/JSON paths to preserve earlier observations')
    if not torch.cuda.is_available():
        raise RuntimeError('Week 3 requires CUDA')

    from torch.utils.cpp_extension import load
    source = Path(__file__).with_name('relu_baseline.cu')
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    benchmark_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    module = load(name='week3_relu_' + source_sha[:12], sources=[str(source)],
                  extra_cuda_cflags=['-O2', '-lineinfo'], verbose=False)
    started = datetime.now(timezone.utc).isoformat()
    records = []
    summaries = []
    correctness = []
    torch.manual_seed(17)
    for n in args.sizes:
        x = torch.randn(n, device='cuda', dtype=torch.float32)
        before = x.clone()
        candidate = lambda: module.relu(x, args.block)
        reference = lambda: torch.relu(x)
        validate(candidate, reference, x)
        for phase, fn in [('candidate', candidate), ('reference', reference)]:
            samples = measure_event(fn, warmup=args.warmup, repeats=args.repeats, groups=args.groups)
            validate(candidate, reference, x)
            assert torch.equal(x, before), 'timed calls modified the input'
            values = [sample['event_ms'] for sample in samples]
            for sample in samples:
                records.append({'phase': phase, 'n': n, **sample})
            summaries.append({
                'phase': phase,
                'n': n,
                'samples': len(values),
                'median_event_ms': statistics.median(values),
                'p90_event_ms': percentile(values, 0.90),
                'min_event_ms': min(values),
                'max_event_ms': max(values),
            })
        correctness.append({'n': n, 'status': 'ok', 'input_preserved': True})

    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_sha
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == benchmark_sha
    report = {
        'week': 3,
        'status': 'ok',
        'correct': True,
        'target': 'frozen_student_relu_baseline',
        'block': args.block,
        'sizes': args.sizes,
        'warmup': args.warmup,
        'repeats': args.repeats,
        'groups': args.groups,
        'timing_source': 'torch.cuda.Event only',
        'cpu_wall_clock_used': False,
        'timing_scope': 'single-call Event interval on current stream; normal output allocation; no CUDA Graph',
        'event_resources': 'created and primed once outside samples; reused across groups',
        'p90_definition': 'sorted samples, linear interpolation at index (count - 1) * 0.90',
        'seed': 17,
        'correctness': correctness,
        'started_utc': started,
        'finished_utc': datetime.now(timezone.utc).isoformat(),
        'device': torch.cuda.get_device_name(),
        'gpu_uuid': str(torch.cuda.get_device_properties().uuid),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'source_sha256': source_sha,
        'benchmark_sha256': benchmark_sha,
        'csv_sha256': None,
        'summaries': summaries,
    }
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('x', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=['phase', 'n', 'group', 'repeat', 'event_ms'])
        writer.writeheader()
        writer.writerows(records)
    report['csv_sha256'] = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    with json_path.open('x', encoding='utf-8') as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write('\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
