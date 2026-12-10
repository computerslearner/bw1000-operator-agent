"""第5课：只改变block，调用原benchmark，保留正确性与全部分组计时。

运行示例：bash scripts/run_gpu.sh -m exercises.block_experiment \
    --output-dir results/learning/05_optimization/round3 --order rotate
每次必须使用尚不存在的输出目录；无需修改CUDA或原计时器。
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SHAPES = (1024, 65536, 1048576)
BLOCKS = (64, 128, 256, 512)


def prepare_output(folder):
    # 即使已有目录只写了一半，也不覆盖；失败现场供学习者排查。
    folder.mkdir(parents=True, exist_ok=False)


def run_command(command, log, timeout):
    """超时终止整个Linux进程组，避免遗留编译/评测子进程。"""
    with log.open('x', encoding='utf-8') as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stream,
                                   stderr=subprocess.STDOUT,
                                   start_new_session=(os.name == 'posix'))
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            if os.name == 'posix':
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            process.wait()
            raise
    if code:
        raise subprocess.CalledProcessError(code, command)


def validate_report(report, n, block, source_sha, evaluator_sha):
    """错误答案、不同源码或无效计时都不能进入性能对照表。"""
    expected = dict(status='ok', correct=True, task='relu', target='exercises',
                    shape=[n], block=block, source_sha256=source_sha,
                    evaluator_sha256=evaluator_sha)
    if report.get('correct') is not True or any(report.get(k) != v for k,v in expected.items()):
        raise ValueError('正确性、形状、block或源码摘要不符合当前实验')
    validation = report.get('validation', {})
    if validation.get('status') != 'ok' or validation.get('cases') != 32:
        raise ValueError('原32例正确性检查未通过')
    for phase in ('candidate_timing', 'reference_timing'):
        timing = report[phase]
        if (timing['warmup'], timing['repeats'], timing['groups']) != (10, 50, 5):
            raise ValueError('计时规则发生变化')
        for samples, median in [('event_groups_ms','event_ms'), ('wall_groups_ms','latency_ms')]:
            values = timing[samples]
            if (len(values) != 5 or any(not math.isfinite(v) or v <= 0 for v in values)
                    or not math.isclose(statistics.median(values), timing[median])):
                raise ValueError('分组计时或中位数无效')


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gpu_snapshot():
    """仅作测量前环境快照，不把瞬时利用率当作全程负载证明。"""
    command = ['nvidia-smi', '--query-gpu=uuid,name,driver_version,memory.used,utilization.gpu,clocks.sm',
               '--format=csv,noheader']
    selected = os.environ.get('CUDA_VISIBLE_DEVICES')
    if selected:
        command += ['-i', selected]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        return dict(command=command, returncode=result.returncode,
                    stdout=result.stdout.strip(), stderr=result.stderr.strip())
    except (OSError, subprocess.TimeoutExpired) as error:
        return dict(command=command, unavailable=str(error))


def experiment(folder, order, timeout):
    prepare_output(folder)
    utc = lambda: datetime.now(timezone.utc).isoformat()
    # 冻结实际运行版本；不把Windows上的练习覆盖到服务器。
    names = ['exercises/cuda_ops.cu', 'operator_bench/benchmark.py',
             'operator_bench/check.py', 'operator_bench/cuda.py',
             'exercises/block_experiment.py', 'scripts/run_gpu.sh']
    source = {name: (ROOT/name).read_bytes() for name in names}
    hashes = {name: hashlib.sha256(data).hexdigest() for name,data in source.items()}
    for name,data in source.items():
        path = folder/'source'/name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    info = dict(status='running', started_utc=utc(), order=order,
                shapes=SHAPES, blocks=BLOCKS, seed=17,
                warmup=10, repeats=50, groups=5, executable=sys.executable,
                source_sha256=hashes, observations=[],
                environment={key:os.environ.get(key) for key in
                             ['CUDA_VISIBLE_DEVICES','CUDA_HOME','TORCH_CUDA_ARCH_LIST','MAX_JOBS']},
                timing_note='原benchmark的5组重复调用平均值；Event与wall分别保存；UTC仅为元数据')
    summary, raw = [], []
    write_json(folder/'run-info.json', info)
    try:
        print('N        block  candidate Event(us)  reference Event(us)', flush=True)
        for shape_index,n in enumerate(SHAPES):
            blocks = list(BLOCKS)
            if order == 'reverse': blocks.reverse()
            if order == 'rotate': blocks = blocks[shape_index:] + blocks[:shape_index]
            for block in blocks:
                stem = f'relu-n{n}-b{block}'
                report_path = folder/(stem+'.json')
                command = [sys.executable, '-m', 'operator_bench.benchmark',
                           '--target','exercises','--task','relu','--n',str(n),
                           '--block',str(block),'--output',str(report_path)]
                observation = dict(n=n, block=block, started_utc=utc(),
                                   command=command, gpu_before=gpu_snapshot())
                info['observations'].append(observation)
                write_json(folder/'run-info.json', info)
                run_command(command, folder/(stem+'.log'), timeout)
                report = json.loads(report_path.read_text(encoding='utf-8'))
                validate_report(report,n,block,hashes['exercises/cuda_ops.cu'],
                                hashes['operator_bench/benchmark.py'])
                if any((ROOT/name).read_bytes() != data for name,data in source.items()):
                    raise ValueError('运行期间源码改变，停止本轮实验')
                c,ref = report['candidate_timing'],report['reference_timing']
                summary.append(dict(n=n,block=block,grid=(n+block-1)//block,
                                    candidate_event_median_us=c['event_ms']*1000,
                                    reference_event_median_us=ref['event_ms']*1000,
                                    candidate_wall_median_us=c['latency_ms']*1000,
                                    reference_wall_median_us=ref['latency_ms']*1000,
                                    wall_speedup_vs_torch=report['speedup']))
                for phase in ('candidate','reference'):
                    t=report[phase+'_timing']
                    for group,(event,wall) in enumerate(zip(t['event_groups_ms'],t['wall_groups_ms']),1):
                        raw.append(dict(n=n,block=block,phase=phase,group=group,calls_in_group=50,
                                        group_average_event_ms=event,group_average_wall_ms=wall))
                observation.update(ended_utc=utc(), correct=True)
                print(f"{n:<8} {block:<6} {c['event_ms']*1000:>19.4f} {ref['event_ms']*1000:>20.4f}",flush=True)
                print('  candidate五组(us)：',[round(v*1000,4) for v in c['event_groups_ms']],flush=True)
                print('  reference五组(us)：',[round(v*1000,4) for v in ref['event_groups_ms']],flush=True)
                write_json(folder/'run-info.json', info)
        write_csv(folder/'summary.csv',summary)
        write_csv(folder/'group-timings.csv',raw)
        info['status']='ok'
    except BaseException as error:
        info.update(status='failed',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        info['ended_utc']=utc()
        write_json(folder/'run-info.json',info)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--order',choices=['forward','reverse','rotate'],default='rotate')
    parser.add_argument('--timeout',type=float,default=120,help='每个候选的超时秒数')
    args=parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout必须为有限正数')
    experiment(args.output_dir.resolve(),args.order,args.timeout)


if __name__ == '__main__':
    main()
