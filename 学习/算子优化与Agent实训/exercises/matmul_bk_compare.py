"""One FP32 MatMul shape, paired candidate vs starting baseline (not PyTorch speedup)."""
import argparse
import csv
import hashlib
import json
import random
import statistics
from datetime import datetime, timezone
from pathlib import Path

import torch

from operator_bench.advanced_f32_check import MATMUL_BK, MATMUL_LAYOUT, MATMUL_SHAPES, check_f32
from operator_bench.advanced_f32_cuda import load_advanced_f32_cuda
from operator_bench.advanced_f32_reference import configure_cuda_precision
from operator_bench.benchmark_f32 import _paired_round, _input_hash
from .profile_one import load_matmul_f32_profile_inputs


def _paired_baseline_round(candidate, baseline, scheduler):
    record = _paired_round(candidate, baseline, scheduler)
    record['baseline'] = record.pop('reference')
    record['pair_order'] = {metric: [['baseline' if name == 'reference' else name for name in order]
                                    for order in pairs] for metric, pairs in record['pair_order'].items()}
    return record


@torch.inference_mode()
@torch.autocast(device_type='cuda', enabled=False)
def compare(shape_id, baseline_task, candidate_task, seed=2026, rounds=3):
    if not 0 <= shape_id < len(MATMUL_SHAPES) or rounds < 1:
        raise ValueError('invalid shape-id or rounds')
    if baseline_task not in ('matmul_f32_tiled', 'matmul_f32_bk16', 'matmul_f32_row_bk16') or candidate_task not in MATMUL_BK:
        raise ValueError('unsupported comparison tasks')
    if baseline_task == candidate_task:
        raise ValueError('candidate must differ from baseline')
    settings = configure_cuda_precision()
    cpu_args, input_file = load_matmul_f32_profile_inputs(shape_id, seed)
    module = load_advanced_f32_cuda()
    validations = {name: check_f32(task=task) for name, task in
                   [('baseline', baseline_task), ('candidate', candidate_task)]}
    args = tuple(t.cuda() for t in cpu_args)
    before = tuple(t.clone() for t in args)
    candidate = lambda: getattr(module, candidate_task)(*args, 256)
    baseline = lambda: getattr(module, baseline_task)(*args, 256)
    scheduler = random.Random(17)
    records = [dict(_paired_baseline_round(candidate, baseline, scheduler), round_id=i) for i in range(rounds)]
    for actual, original in zip(args, before):
        if not torch.equal(actual.view(torch.uint8), original.view(torch.uint8)):
            raise AssertionError('comparison changed an input')
    timing = {}
    for name in ('candidate', 'baseline'):
        events = [value for record in records for value in record[name]['event']['samples_us']]
        wall = [value for record in records for value in record[name]['wall']['group_mean_us']]
        timing[name] = dict(event_single_us=statistics.median(events), wall_group_mean_us=statistics.median(wall))
    root = Path(__file__).resolve().parents[1]
    files = ['exercises/advanced_f32_cuda.cu', 'exercises/matmul_bk_compare.py',
             'exercises/profile_one.py', 'operator_bench/benchmark_f32.py',
             'operator_bench/advanced_f32_check.py', 'operator_bench/advanced_f32_reference.py',
             'operator_bench/advanced_f32_cuda.py']
    return dict(status='provisional_pass', correct=True, task_id='OP06', numeric_profile='F32-v1',
        shape_id=f'G{shape_id+1:02d}', shape=list(MATMUL_SHAPES[shape_id]), seed=seed,
        baseline_task=baseline_task, candidate_task=candidate_task,
        baseline_bk=MATMUL_BK.get(baseline_task, 16), candidate_bk=MATMUL_BK[candidate_task],
        baseline_load_layout=MATMUL_LAYOUT[baseline_task], candidate_load_layout=MATMUL_LAYOUT[candidate_task],
        bm=16, bn=16, block=256, input_file=str(input_file), input_sha256=_input_hash(args),
        validation_reference='torch.matmul with IEEE FP32', validation=validations,
        performance_comparator='starting CUDA baseline; not the official PyTorch reference',
        timing=timing, rounds=records,
        baseline_over_candidate_wall_ratio=timing['baseline']['wall_group_mean_us']/timing['candidate']['wall_group_mean_us'],
        timing_protocol_id='weekly-v2.0-op06-baseline-paired-diagnostic-v1', scheduling_seed=17,
        timing_scope='normal calls including output allocation; Event and wall sampled separately',
        tolerance_status='provisional', atol=1e-4, rtol=1e-4, precision_settings=settings,
        device=str(torch.cuda.get_device_properties(0)), torch=torch.__version__, cuda=torch.version.cuda,
        source_sha256={name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files},
        recorded_at=datetime.now(timezone.utc).isoformat())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shape-id', type=int, default=5)
    parser.add_argument('--baseline-task', choices=('matmul_f32_tiled', 'matmul_f32_bk16', 'matmul_f32_row_bk16'), default='matmul_f32_bk16')
    parser.add_argument('--candidate-task', choices=tuple(MATMUL_BK), default='matmul_f32_bk32')
    parser.add_argument('--seed', type=int, choices=(2026, 2027), default=2026)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--output', required=True)
    args = vars(parser.parse_args())
    output = Path(args.pop('output'))
    if output.exists() or output.with_suffix('.csv').exists():
        parser.error('output exists; use a new observation path')
    try:
        report = compare(**args)
        code = 0
    except Exception as error:
        report = dict(status='error', correct=False, error=str(error), **args)
        code = 1
    output.parent.mkdir(parents=True, exist_ok=True)
    report['run_id'] = output.stem
    if code == 0:
        csv_path = output.with_suffix('.csv')
        with csv_path.open('x', encoding='utf-8', newline='') as handle:
            fields = ['run_id', 'task_id', 'numeric_profile', 'shape_id', 'seed', 'implementation', 'candidate_id',
                      'round_id', 'metric', 'sample_id', 'inner_repeats', 'elapsed_us', 'group_total_us',
                      'timing_protocol_id', 'tolerance_version']
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for record in report['rounds']:
                for name in ('baseline', 'candidate'):
                    for metric, key, repeats in [('event', 'samples_us', 1), ('wall', 'group_mean_us', 50)]:
                        values = record[name][metric]
                        for index, elapsed in enumerate(values[key]):
                            row = {field: report[field] for field in ('run_id', 'task_id', 'numeric_profile', 'shape_id', 'seed', 'timing_protocol_id')}
                            writer.writerow(dict(row, implementation=name, candidate_id=report[name+'_task']+'-b256',
                                round_id=record['round_id'], metric='event_single_us' if metric=='event' else 'wall_group_mean_us',
                                sample_id=index, inner_repeats=repeats, elapsed_us=elapsed,
                                group_total_us=values['group_total_us'][index] if metric=='wall' else '',
                                tolerance_version='OP06-F32-v1-provisional-atol0.0001-rtol0.0001'))
        report['raw_csv'] = str(csv_path)
    with output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({key: report[key] for key in ('status', 'shape_id', 'baseline_over_candidate_wall_ratio', 'error') if key in report}))
    raise SystemExit(code)


if __name__ == '__main__':
    main()
