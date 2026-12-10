"""Collect bounded, separate Nsight captures for reviewed representative cases."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import time

from .operator_comparison import ROOT, VARIANTS, write_json

CUDA_BIN = Path('/usr/local/cuda-12.9/bin')


def execute(command, log_path, timeout=180):
    start = time.perf_counter()
    with log_path.open('w', encoding='utf-8') as stream:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            import os
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            code = -1
    return dict(command=command, returncode=code, elapsed_seconds=time.perf_counter() - start,
                log=log_path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    jobs = []
    cases = [
        ('relu', ['--n', '1048576']),
        ('add_relu', ['--n', '1048576']),
        ('reduce_sum', ['--rows', '512', '--n', '4096']),
        ('softmax', ['--rows', '512', '--n', '4096']),
        ('rmsnorm', ['--rows', '512', '--n', '4096']),
        ('matmul', ['--m', '256', '--k', '2048', '--out-n', '256']),
    ]
    for task, shape_args in cases:
        for variant in ['reference'] + [v[0] for v in VARIANTS[task]]:
            stem = task + '-' + variant
            workload = ['bash', 'scripts/run_gpu.sh', '-m', 'exercises.profile_one',
                        '--task', task, '--variant', variant, *shape_args]
            nsys_prefix = output / ('nsys-' + stem)
            command = [str(CUDA_BIN / 'nsys'), 'profile', '--trace=cuda,nvtx',
                       '--sample=none', '--cpuctxsw=none', '--capture-range=cudaProfilerApi',
                       '--capture-range-end=stop', '-o', str(nsys_prefix),
                       *workload, '--iterations', '5']
            job = dict(task=task, variant=variant, tool='nsys', **execute(
                command, output / ('nsys-' + stem + '.log')))
            jobs.append(job)
            if job['returncode'] == 0:
                jobs.append(dict(task=task, variant=variant, tool='nsys-stats', **execute(
                    [str(CUDA_BIN / 'nsys'), 'stats', '--report',
                     'cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum', '--format', 'csv',
                     '--output', str(output / ('stats-' + stem)), str(nsys_prefix) + '.nsys-rep'],
                    output / ('stats-' + stem + '.log'))))
            if variant != 'reference':
                command = [str(CUDA_BIN / 'ncu'), '--profile-from-start', 'off',
                           '--target-processes', 'all', '--launch-count', '1',
                           '--section', 'LaunchStats', '--section', 'Occupancy',
                           '--section', 'SpeedOfLight', '--section', 'MemoryWorkloadAnalysis',
                           '--section', 'WarpStateStats', '--csv',
                           '-o', str(output / ('ncu-' + stem)), *workload, '--iterations', '1']
                jobs.append(dict(task=task, variant=variant, tool='ncu', **execute(
                    command, output / ('ncu-' + stem + '.csv'))))
            write_json(output / 'jobs.json', jobs)
            print(json.dumps(dict(task=task, variant=variant, completed_jobs=len(jobs),
                                  latest_returncode=jobs[-1]['returncode'])), flush=True)
    write_json(output / 'jobs.json', jobs)


if __name__ == '__main__':
    main()
