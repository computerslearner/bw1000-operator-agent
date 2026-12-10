"""第 3 课：调用自己的计时器，打印三种规模的真实 Event 计时。"""

import argparse
import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import torch

from exercises.timing import measure
from operator_bench.cuda import load_cuda
from operator_bench.check import check


def validate_candidate(fn, x, before):
    """计时之外验证结果与输入保护；任何一项失败都拒绝性能比较。"""
    y = fn()
    expected = torch.relu(before)
    assert (y.shape, y.dtype, y.device) == (expected.shape, expected.dtype, expected.device)
    torch.testing.assert_close(y, expected, rtol=1e-5, atol=1e-6)
    assert torch.equal(x, before), '输入被修改'


@torch.inference_mode()
def run_basic():
    block = 256
    warmup = 10
    repeats = 50
    groups = 5

    # 编译/加载和输入生成不放进 fn，避免混入正式计时。
    module = load_cuda('exercises')
    torch.manual_seed(17)

    for n in [1024, 65536, 1048576]:
        x = torch.randn(n, device='cuda', dtype=torch.float32)
        before = x.clone()

        def fn():
            return module.relu(x, block)

        # 正确性检查放在计时外；不能只测一个错误实现的速度。
        torch.testing.assert_close(fn(), torch.relu(x))

        samples = []
        for _ in range(groups):
            milliseconds = measure(fn, warmup=warmup, repeats=repeats)
            samples.append(milliseconds)

        assert torch.equal(x, before), '输入被修改'
        print(json.dumps({
            'n': n,
            'block': block,
            'warmup': warmup,
            'repeats': repeats,
            'groups': groups,
            'event_groups_ms': samples,
            'median_event_ms': statistics.median(samples),
        }), flush=True)


def collect_groups(fn, x, before, *, phase, target, warmup=10, repeats=50, groups=5):
    synchronized = phase != 'removed_sync'
    validate_candidate(fn, x, before)
    raw = []
    for group in range(1, groups + 1):
        try:
            milliseconds = measure(fn, warmup=warmup, repeats=repeats,
                                   synchronize=synchronized)
            sample = dict(group=group, status='ok', event_ms=milliseconds)
        except RuntimeError as error:
            if synchronized:
                raise
            # 删同步是故意的错误计时实验；记录失败，不能把失败当成0毫秒。
            sample = dict(group=group, status='timing_read_error', event_ms=None,
                          error=str(error))
        finally:
            if not synchronized:
                # 读取尝试已经结束；此处只清理未完成工作，不补算耗时。
                torch.cuda.synchronize()
        raw.append(sample)
        print(json.dumps(dict(phase=phase, target=target, n=x.numel(), **sample)), flush=True)
    validate_candidate(fn, x, before)
    values = [sample['event_ms'] for sample in raw]
    valid = synchronized and all(value is not None and value > 0 for value in values)
    if synchronized and not valid:
        raise RuntimeError('同步计时未产生有效正耗时，拒绝比较')
    return dict(phase=phase, target=target, synchronize=synchronized,
                valid_for_comparison=valid, raw_groups=raw,
                median_event_ms=statistics.median(values) if valid else None)


@torch.inference_mode()
def run_sync_experiment(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'保留已有观察，请为新运行指定不同的 --output：{output}')
    root = Path(__file__).resolve().parents[1]
    source_paths = ['exercises/timing.py', 'exercises/run_timing.py',
                    'exercises/cuda_ops.cu', 'operator_bench/check.py', 'operator_bench/cuda.py']
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in source_paths}
    started = datetime.now(timezone.utc).isoformat()
    module = load_cuda('exercises')
    validation = check(target='exercises', device='cuda', task='relu', block=256)
    print(json.dumps(dict(kind='correctness', **validation)), flush=True)
    torch.manual_seed(17)
    results = []
    for n in [1024, 65536, 1048576]:
        x = torch.randn(n, device='cuda', dtype=torch.float32)
        before = x.clone()
        candidate = lambda: module.relu(x, 256)
        reference = lambda: torch.relu(x)
        phases = [collect_groups(candidate, x, before, phase=phase, target='exercises')
                  for phase in ['with_sync', 'removed_sync', 'restored_sync']]
        reference_time = collect_groups(reference, x, before, phase='reference_sync', target='torch.relu')
        # 只有正确且有完成等待的结果才允许进入性能比值。
        restored = phases[-1]
        assert restored['valid_for_comparison'] and reference_time['valid_for_comparison']
        results.append(dict(n=n, correct=True, input_preserved=True, phases=phases,
                            reference=reference_time,
                            event_speedup=reference_time['median_event_ms'] / restored['median_event_ms']))
    assert hashes == {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in source_paths}
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    report = dict(status='ok', correct=True, task='relu', target='exercises', block=256,
                  warmup=10, repeats=50, groups=5, validation=validation, results=results,
                  started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
                  source_sha256=hashes, torch=torch.__version__, cuda=torch.version.cuda,
                  device=props.name, gpu_uuid=str(props.uuid),
                  timing_scope='current-stream CUDA Events, average per call; includes output allocation in fn',
                  comparison='torch.relu synchronized Event median / exercises restored-sync Event median',
                  note='Removed-sync readings are diagnostics, excluded from speedup. Shared GPU development observation.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write('\n')
    print(json.dumps(dict(status='ok', correct=True, output=str(output))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sync-experiment', action='store_true', help='运行保留/删除/恢复同步独立任务')
    parser.add_argument('--output', default='results/learning/03_timing/sync-experiment.json')
    args = parser.parse_args()
    if args.sync_experiment:
        run_sync_experiment(args.output)
    else:
        run_basic()


if __name__ == '__main__':
    main()
