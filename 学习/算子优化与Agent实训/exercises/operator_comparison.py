"""Run reviewed CUDA candidates through the existing benchmark; retain every result.

This is an assistant experiment/reproduction tool. Manual lessons keep using one
operator_bench.check/benchmark command at a time. No model calls or GPU parallelism.
"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
LENGTHS = (256, 1024, 4096, 65536, 1048576, 4194304, 1003, 1048583)
ROWS = ((1, 128), (16, 256), (128, 1024), (512, 4096),
        (4096, 256), (32, 8192), (7, 1003), (129, 4097))
MATRICES = ((16, 16, 16), (64, 64, 64), (256, 256, 256),
            (512, 512, 512), (128, 512, 2048), (2048, 512, 128),
            (127, 129, 255), (1024, 1024, 1024),
            (128, 1024, 128), (256, 2048, 256),
            (512, 4096, 512), (257, 2051, 263))  # M,K,N throughout.
CASES = dict(relu=tuple((n,) for n in LENGTHS),
             add_relu=tuple((n,) for n in LENGTHS),
             reduce_sum=ROWS, softmax=ROWS, rmsnorm=ROWS, matmul=MATRICES)
# (reader label, actual entry point, block, tile). No performance claim in labels.
VARIANTS = {
    'relu': (('cuda', 'relu', 256, 0),),
    'add_relu': (('fused', 'add_relu', 256, 0),),
    'reduce_sum': (('baseline', 'reduce_sum', 256, 0),
                   ('warp', 'reduce_sum_warp', 256, 0)),
    'softmax': (('baseline', 'softmax', 256, 0), ('warp', 'softmax_warp', 256, 0)),
    'rmsnorm': (('baseline', 'rmsnorm', 256, 0), ('warp', 'rmsnorm_warp', 256, 0)),
    'matmul': (('naive', 'matmul', 256, 0),
               ('shared16', 'matmul_tiled', 256, 0),
               ('tuned16-b256', 'matmul_tiled', 256, 16),
               ('tuned16-b128', 'matmul_tiled', 128, 16),
               ('tuned32-b256', 'matmul_tiled', 256, 32)),
}


def extract_metrics(report):
    if report.get('status') != 'ok' or report.get('correct') is not True:
        raise ValueError('failed correctness/status cannot enter timing ranking')
    for name in ('candidate_timing', 'reference_timing'):
        timing = report[name]
        if tuple(timing[key] for key in ('warmup', 'repeats', 'groups')) != (10, 50, 5):
            raise ValueError('unexpected timing protocol')
        for key in ('event_groups_ms', 'wall_groups_ms'):
            values = timing[key]
            if len(values) != 5 or any(not math.isfinite(x) or x <= 0 for x in values):
                raise ValueError('invalid raw timing groups')
        for key in ('event_ms', 'latency_ms'):
            if not math.isfinite(timing[key]) or timing[key] <= 0:
                raise ValueError('invalid median')
    candidate, reference = report['candidate_timing'], report['reference_timing']
    return dict(event_us=candidate['event_ms'] * 1000,
                wall_us=candidate['latency_ms'] * 1000,
                reference_event_us=reference['event_ms'] * 1000,
                reference_wall_us=reference['latency_ms'] * 1000,
                speedup_vs_reference=reference['event_ms'] / candidate['event_ms'])


def work_items(tasks, rounds=3, shape_index=None):
    items = []
    for round_index in range(rounds):
        for task in tasks:
            shapes = list(enumerate(CASES[task]))
            if shape_index is not None:
                shapes = [shapes[shape_index]]
            for index, shape in shapes:
                choices = VARIANTS[task] if round_index % 2 == 0 else VARIANTS[task][::-1]
                for label, entry, block, tile in choices:
                    items.append(dict(task=task, shape=shape, shape_index=index,
                                      variant=label, entry=entry, block=block,
                                      tile=tile, round=round_index + 1))
    return items


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def snapshot():
    commands = {
        'gpu': ['nvidia-smi', '--query-gpu=index,name,uuid,driver_version,memory.total,memory.used,utilization.gpu,clocks.sm,power.draw', '--format=csv'],
        'compute_processes': ['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv'],
        'nvcc': [os.environ.get('CUDA_HOME', '/usr/local/cuda-12.9') + '/bin/nvcc', '--version'],
        'compiler': [os.environ.get('CXX', '/usr/bin/g++'), '--version'],
    }
    result = {}
    for name, command in commands.items():
        try:
            proc = subprocess.run(command, capture_output=True, text=True, timeout=15)
            result[name] = dict(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
        except (OSError, subprocess.TimeoutExpired) as error:
            result[name] = dict(error=str(error))
    return result


def run_one(item, output, timeout):
    shape = item['shape']
    stem = f"{item['task']}-{'x'.join(map(str, shape))}-{item['variant']}-r{item['round']}"
    report_path, log_path = output / 'raw' / (stem + '.json'), output / 'logs' / (stem + '.log')
    command = [sys.executable, '-m', 'operator_bench.benchmark', '--target', 'exercises',
               '--task', item['entry'], '--block', str(item['block']), '--tile', str(item['tile']),
               '--timing-metric', 'event', '--output', str(report_path)]
    if item['task'] == 'matmul':
        command += ['--m', str(shape[0]), '--k', str(shape[1]), '--out-n', str(shape[2])]
    elif len(shape) == 2:
        command += ['--rows', str(shape[0]), '--n', str(shape[1])]
    else:
        command += ['--n', str(shape[0])]
    started = time.perf_counter()
    failure = None
    with log_path.open('w', encoding='utf-8') as log:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            returncode, failure = -1, 'timeout'
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding='utf-8'))
    else:
        report = dict(status='error', correct=False, error=failure or 'no report')
        write_json(report_path, report)
    row = {**item, 'shape': json.dumps(shape), 'process_returncode': returncode,
           'elapsed_seconds': time.perf_counter() - started,
           'report': str(report_path.relative_to(output)), 'log': str(log_path.relative_to(output))}
    try:
        if returncode != 0:
            raise ValueError(failure or report.get('error', f'exit {returncode}'))
        row.update(status='ok', **extract_metrics(report))
    except (ValueError, KeyError, TypeError) as error:
        row.update(status='error', error=str(error))
    return row


def write_tables(output, rows):
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with (output / 'runs.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    raw_fields = ['task', 'shape', 'variant', 'round', 'role', 'metric', 'group',
                  'sample_kind', 'raw_ms', 'report']
    with (output / 'raw-groups.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=raw_fields)
        writer.writeheader()
        for row in rows:
            if row['status'] != 'ok':
                continue
            report = json.loads((output / row['report']).read_text(encoding='utf-8'))
            for role in ('candidate', 'reference'):
                for metric in ('event', 'wall'):
                    for index, value in enumerate(report[role + '_timing'][metric + '_groups_ms'], 1):
                        writer.writerow({**{key: row[key] for key in ('task', 'shape', 'variant', 'round', 'report')},
                                         'role': role, 'metric': metric, 'group': index,
                                         'sample_kind': 'mean_of_50_calls', 'raw_ms': value})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', nargs='+', choices=tuple(CASES), default=list(CASES))
    parser.add_argument('--shape-index', type=int)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.rounds < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('rounds and timeout must be positive')
    if args.shape_index is not None and any(not 0 <= args.shape_index < len(CASES[t]) for t in args.task):
        parser.error('shape-index outside selected tasks')
    output = args.output_dir.resolve()
    sources = ('exercises/cuda_ops.cu', 'exercises/advanced_cuda.cu',
               'operator_bench/benchmark.py', 'operator_bench/check.py',
               'operator_bench/advanced_check.py', 'operator_bench/cuda.py',
               'operator_bench/advanced_cuda.py', 'scripts/run_gpu.sh',
               'exercises/operator_comparison.py')
    hashes = {name: digest(ROOT / name) for name in sources}
    items = work_items(args.task, args.rounds, args.shape_index)
    if args.resume:
        manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
        if manifest['source_hashes'] != hashes or manifest['items'] != json.loads(json.dumps(items)):
            parser.error('resume source/experiment mismatch; preserve old run')
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'raw').mkdir()
        (output / 'logs').mkdir()
        (output / 'sources').mkdir()
        import torch
        manifest = dict(recorded_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                        executor='assistant', platform='RTX5090-development',
                        formal_performance_eligible=False,
                        protocol=dict(seed=17, warmup=10, repeats=50, groups=5,
                                      sample_kind='group_mean', main_metric='event',
                                      candidate_reference_order='candidate then reference',
                                      variant_order='forward/reverse/forward across three rounds'),
                        source_hashes=hashes, items=items, before=snapshot(),
                        torch=torch.__version__, cuda=torch.version.cuda,
                        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                        float32_matmul_precision=torch.get_float32_matmul_precision(),
                        env={key: os.environ.get(key) for key in
                             ('CC', 'CXX', 'CUDA_HOME', 'TORCH_CUDA_ARCH_LIST', 'CUDA_VISIBLE_DEVICES')})
        write_json(output / 'manifest.json', manifest)
        for name in sources:
            (output / 'sources' / name.replace('/', '__')).write_bytes((ROOT / name).read_bytes())
    rows = []
    for index, item in enumerate(items, 1):
        stem = f"{item['task']}-{'x'.join(map(str, item['shape']))}-{item['variant']}-r{item['round']}"
        record = output / 'raw' / (stem + '.run.json')
        if args.resume and record.exists():
            row = json.loads(record.read_text(encoding='utf-8'))
        else:
            row = run_one(item, output, args.timeout)
            write_json(record, row)
        rows.append(row)
        print(json.dumps(dict(completed=index, total=len(items), task=item['task'],
                              shape=item['shape'], variant=item['variant'], round=item['round'],
                              status=row['status'], event_us=row.get('event_us'),
                              error=row.get('error')), ensure_ascii=False), flush=True)
    write_tables(output, rows)
    manifest['after'] = snapshot()
    manifest['complete'] = True
    manifest['counts'] = dict(total=len(rows), ok=sum(r['status'] == 'ok' for r in rows),
                              failed=sum(r['status'] != 'ok' for r in rows))
    write_json(output / 'manifest.json', manifest)
    print(json.dumps(manifest['counts']), flush=True)


if __name__ == '__main__':
    main()
