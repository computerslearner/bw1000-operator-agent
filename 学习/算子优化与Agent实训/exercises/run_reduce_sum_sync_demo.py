"""第4课有超时的同步对照；错误CUDA不进入常规单元测试或性能比较。

服务器项目根目录：
    timeout -k 5s 120s bash scripts/run_gpu.sh \
        exercises/run_reduce_sum_sync_demo.py \
        --output results/learning/04_reduce_sum/evidence/sync-demo

每个子进程有独立超时，超时后杀掉整个子进程组；不重置共享GPU。
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def run_bounded(argv, limit, log):
    """超时由主机时钟控制，只用于故障实验的终止，不作为GPU性能数据。"""
    started = datetime.now(timezone.utc).isoformat()
    process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, start_new_session=True)
    timed_out = False
    try:
        output, _ = process.communicate(timeout=limit)
    except subprocess.TimeoutExpired:
        timed_out = True
        # 只终止本实验启动的进程组，包括诊断工具的子进程。
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate(timeout=5)
    log.write_text(output, encoding='utf-8')
    return {'command':argv, 'timeout_seconds':limit, 'timed_out':timed_out,
            'exit_code':process.returncode, 'started_utc':started,
            'finished_utc':datetime.now(timezone.utc).isoformat(), 'log':log.name}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('保留原始观察；请为新实验指定新的输出目录')
    output = args.output.resolve()
    cuda = Path(os.environ.get('CUDA_HOME', '/usr/local/cuda-12.9'))
    nvcc = cuda/'bin/nvcc'
    sanitizer = cuda/'bin/compute-sanitizer'
    if not nvcc.is_file() or not sanitizer.is_file():
        raise RuntimeError('需要现有nvcc和Compute Sanitizer，不自动安装或修改系统')
    output.mkdir(parents=True)
    source = ROOT/'exercises/reduce_sum_sync_demo.cu'
    student = ROOT/'exercises/cuda_ops.cu'
    digest = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    student_before = digest(student)
    build = ROOT/'temp/lesson4-sync-demo'
    build.mkdir(parents=True, exist_ok=True)
    binary = build/'reduce_sum_sync_demo'
    records = {}
    records['compile'] = run_bounded([str(nvcc),'-std=c++17','-O2','-lineinfo',
                                     '-arch=sm_120',str(source),'-o',str(binary)],45,output/'compile.log')
    if records['compile']['exit_code'] != 0:
        raise RuntimeError('编译未完成；详见compile.log')
    records['good'] = run_bounded([str(binary),'good'],10,output/'good.log')
    if records['good']['exit_code'] != 0:
        raise RuntimeError('正确版本未通过；不运行错误版本')
    common = [str(sanitizer),'--tool','synccheck','--error-exitcode','86']
    records['good_synccheck'] = run_bounded(common+[str(binary),'good'],20,output/'good-synccheck.log')
    if records['good_synccheck']['exit_code'] != 0:
        raise RuntimeError('正确版本诊断未通过；不运行错误版本，详见日志')
    records['bad_synccheck'] = run_bounded(common+[str(binary),'bad'],20,output/'bad-synccheck.log')
    bad = records['bad_synccheck']
    diagnostic = (output/'bad-synccheck.log').read_text()
    bad['barrier_diagnostic_seen'] = 'Barrier error detected' in diagnostic
    if bad['timed_out']:
        outcome = '错误版本超过20秒，已终止整个实验子进程组；未声称所有平台均挂起'
    elif bad['barrier_diagnostic_seen']:
        outcome = 'synccheck检测到屏障错误；本次不以是否挂起判断正确性'
    else:
        outcome = '未观察到预期屏障诊断；保留实际输出，不能据此证明错误写法正确'
    assert digest(student) == student_before, '学生源码发生变化'
    report = {'records':records, 'outcome':outcome,
              'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
              'source_sha256':digest(source), 'runner_sha256':digest(Path(__file__)),
              'student_source_sha256':student_before, 'student_source_unchanged':True,
              'hand_trace':{'input':[1,2,3,4,5], 'conceptual_block':4,
                            'local':[6,2,3,4], 'step2_active':[9,6], 'step1_active':[15]},
              'floating_point_gpu_expected':{'left_associated':0,'cancel_large_first':1},
              'timing_scope':'故障诊断与手算/数值演示；没有性能计时或加速比'}
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))


if __name__ == '__main__':
    main()
