"""One OP03 warp reduction candidate: check, paired benchmark, or single capture."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import statistics

import torch

from .advanced_f32_check import SHAPES, _softmax_cases, _inputs, _check_softmax_case
from .advanced_f32_cuda import load_advanced_f32_cuda
from .advanced_f32_reference import configure_cuda_precision, ref_softmax_f32
from .benchmark_f32 import _paired_round

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / 'results/learning/11_v2_f32/softmax-inputs'
SOURCES = ['exercises/softmax_f32_warp.cu', 'operator_bench/softmax_warp_f32.py',
           'tests/test_softmax_warp_f32.py', 'exercises/advanced_f32_cuda.cu',
           'operator_bench/advanced_f32_check.py', 'operator_bench/advanced_f32_cuda.py',
           'operator_bench/advanced_f32_reference.py', 'operator_bench/benchmark_f32.py',
           'results/learning/11_v2_f32/softmax-warp-plan.json']


def source_hashes():
    return {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in SOURCES}


def archived(case_id, expected):
    path = INPUTS / (case_id + '.pt')
    actual = torch.load(path, map_location='cpu', weights_only=True)
    if (not isinstance(actual, torch.Tensor) or actual.dtype != torch.float32 or
            actual.shape != expected.shape or not actual.is_contiguous() or
            not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))):
        raise ValueError('archived input differs: ' + str(path))
    return actual, path


def load_warp():
    if not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError('NVIDIA CUDA PyTorch required')
    from torch.utils.cpp_extension import load
    source = ROOT / 'exercises/softmax_f32_warp.cu'
    headers = ROOT / 'temp/python-dev/usr/include'
    includes = [str(headers / 'python3.10'), str(headers)] if headers.exists() else []
    return load(name='oplab_softmax_f32_warp_' + hashlib.sha256(source.read_bytes()).hexdigest()[:12],
                sources=[str(source)], extra_include_paths=includes,
                extra_cuda_cflags=['-O2', '-lineinfo'], verbose=False)


def function(variant):
    if variant not in ('baseline', 'warp'):
        raise ValueError('variant must be baseline or warp')
    if variant == 'baseline':
        module = load_advanced_f32_cuda()
        return lambda x: module.softmax_f32(x, 256)
    module = load_warp()
    return lambda x: module.softmax_f32_warp(x, 256)


@torch.inference_mode()
@torch.autocast(device_type='cuda', enabled=False)
def check(variant='warp'):
    settings = configure_cuda_precision()
    fn = function(variant)
    records = []
    for case_id, seed, expected in _softmax_cases():
        cpu, path = archived(case_id, expected)
        records.append(dict(_check_softmax_case(fn, cpu, 'cuda', path), case_id=case_id, seed=seed))
    x = _inputs('softmax_f32', (3, 33), 2026, 'cuda')[0]
    first = fn(x)
    before = first.clone()
    x[:, 0].add_(2)
    second = fn(x)
    torch.cuda.synchronize()
    torch.testing.assert_close(second, ref_softmax_f32(x.clone()), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(first, before, atol=0, rtol=0)
    return dict(status='provisional_pass', correct=True, task_id='OP03', numeric_profile='F32-v1',
                variant=variant, cases=len(records), case_results=records,
                same_input_address_check=True, output_lifetime_check=True,
                atol=1e-5, rtol=1e-5, tolerance_status='provisional',
                precision_settings=settings, source_sha256=source_hashes())


def inputs(shape_id):
    if type(shape_id) is not int or not 0 <= shape_id < 8:
        raise ValueError('shape-id must be 0..7')
    expected = _inputs('softmax_f32', SHAPES['softmax_f32'][shape_id], 2026, 'cpu')[0]
    return archived(f'R{shape_id + 1:02d}-random-2026', expected)


@torch.inference_mode()
@torch.autocast(device_type='cuda', enabled=False)
def compare(shape_id):
    settings = configure_cuda_precision()
    cpu, path = inputs(shape_id)
    validations = {v: check(v) for v in ('baseline', 'warp')}
    baseline, candidate = function('baseline'), function('warp')
    x = cpu.cuda()
    scheduler = random.Random(17)
    rounds = []
    for i in range(3):
        record = _paired_round(lambda: candidate(x), lambda: baseline(x), scheduler)
        record['baseline'] = record.pop('reference')
        record['pair_order'] = {k: [['baseline' if n == 'reference' else n for n in pair]
                                    for pair in pairs] for k, pairs in record['pair_order'].items()}
        rounds.append(dict(record, round_id=i))
    if not torch.equal(x.cpu().view(torch.uint8), cpu.view(torch.uint8)):
        raise AssertionError('timing workload changed input')
    timing = {}
    for side in ('baseline', 'candidate'):
        events = [v for r in rounds for v in r[side]['event']['samples_us']]
        walls = [v for r in rounds for v in r[side]['wall']['group_mean_us']]
        timing[side] = dict(event_single_us=statistics.median(events),
                            wall_group_mean_us=statistics.median(walls))
    return dict(status='provisional_pass', correct=True, task_id='OP03', spec_version='weekly-v2.0',
                numeric_profile='F32-v1', shape_id=f'R{shape_id+1:02d}', shape=list(cpu.shape), seed=2026,
                baseline='softmax_f32', candidate='softmax_f32_warp', block=256,
                timing=timing, rounds=rounds, validation=validations,
                baseline_over_candidate_wall_ratio=timing['baseline']['wall_group_mean_us']/timing['candidate']['wall_group_mean_us'],
                comparison='starting CUDA baseline; not a PyTorch performance comparison',
                input_file=str(path), input_sha256=hashlib.sha256(cpu.numpy().tobytes()).hexdigest(),
                source_sha256=source_hashes(), precision_settings=settings,
                timing_protocol_id='weekly-v2.0-op03-warp-baseline-paired-diagnostic-v1',
                tolerance_status='provisional', atol=1e-5, rtol=1e-5,
                torch=torch.__version__, cuda=torch.version.cuda, device=str(torch.cuda.get_device_properties(0)),
                recorded_at=datetime.now(timezone.utc).isoformat())


@torch.inference_mode()
@torch.autocast(device_type='cuda', enabled=False)
def profile(shape_id, variant, iterations):
    from exercises.profile_one import _capture
    if iterations < 1:
        raise ValueError('iterations must be positive')
    settings = configure_cuda_precision()
    cpu, path = inputs(shape_id)
    fn = function(variant)
    validation = _check_softmax_case(fn, cpu, 'cuda', path)
    x = cpu.cuda()
    _capture(lambda: fn(x), f'oplab:OP03:F32-warp:R{shape_id+1:02d}:{variant}', iterations, 20)
    if not torch.equal(x.cpu().view(torch.uint8), cpu.view(torch.uint8)):
        raise AssertionError('profile workload changed input')
    return dict(status='provisional_pass', task_id='OP03', numeric_profile='F32-v1',
                shape_id=f'R{shape_id+1:02d}', shape=list(cpu.shape), variant=variant,
                iterations=iterations, warmup=20, input_file=str(path),
                input_sha256=validation['input_sha256'], validation=validation,
                source_sha256=source_hashes(), precision_settings=settings,
                note='profiler only; excluded from normal timing')


def write_csv(path, report):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['shape_id', 'round_id', 'implementation', 'metric', 'sample_id',
                         'inner_repeats', 'elapsed_us', 'group_total_us'])
        for r in report['rounds']:
            for side in ('baseline', 'candidate'):
                for metric, key, repeats in [('event', 'samples_us', 1), ('wall', 'group_mean_us', 50)]:
                    t = r[side][metric]
                    for i, value in enumerate(t[key]):
                        writer.writerow([report['shape_id'], r['round_id'], side, metric, i, repeats,
                                         value, t['group_total_us'][i] if metric == 'wall' else ''])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('check', 'compare', 'profile'), default='check')
    p.add_argument('--variant', choices=('baseline', 'warp'), default='warp')
    p.add_argument('--shape-id', type=int, choices=range(8), default=3)
    p.add_argument('--iterations', type=int, default=1)
    p.add_argument('--output')
    a = p.parse_args()
    out = Path(a.output) if a.output else None
    if a.mode != 'check' and out is None:
        p.error('compare/profile requires a new --output')
    if out and (out.exists() or (a.mode == 'compare' and out.with_suffix('.csv').exists())):
        p.error('output exists; do not overwrite an observation')
    try:
        r = check(a.variant) if a.mode == 'check' else (
            compare(a.shape_id) if a.mode == 'compare' else profile(a.shape_id, a.variant, a.iterations))
        code = 0
    except Exception as error:
        r, code = dict(status='error', correct=False, error=str(error)), 1
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        if code == 0 and a.mode == 'compare':
            write_csv(out.with_suffix('.csv'), r)
        with out.open('x', encoding='utf-8') as handle:
            json.dump(r, handle, ensure_ascii=False, indent=2)
    print(json.dumps({k: r[k] for k in ('status', 'variant', 'cases', 'shape_id',
                                       'baseline_over_candidate_wall_ratio', 'error') if k in r}))
    raise SystemExit(code)


if __name__ == '__main__':
    main()
