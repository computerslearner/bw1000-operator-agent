"""Recompute the comparison tables and Chinese reading report from raw evidence."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics

from .operator_comparison import CASES, ROOT, extract_metrics

NAMES = dict(relu='ReLU（补充）', add_relu='Add+ReLU', reduce_sum='ReduceSum',
             softmax='Softmax', rmsnorm='RMSNorm', matmul='MatMul')


def median(values):
    return statistics.median(values)


def percentile(values, fraction=0.9):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def csv_write(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(output):
    records = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((output / 'raw').glob('*.run.json'))]
    groups = {}
    for row in records:
        key = row['task'], tuple(json.loads(row['shape'])), row['variant']
        groups.setdefault(key, []).append(row)
    summary, lookup = [], {}
    for (task, shape, variant), rows in groups.items():
        valid = [row for row in rows if row['status'] == 'ok' and row['process_returncode'] == 0]
        reports = [json.loads((output / row['report']).read_text(encoding='utf-8')) for row in valid]
        for report in reports:
            extract_metrics(report)
        record = dict(task=task, input_shape='x'.join(map(str, shape)),
                      dtype='FP16' if task in ('softmax', 'rmsnorm', 'matmul') else 'FP32',
                      variant=variant, block=rows[0]['block'], tile=rows[0]['tile'],
                      successful_rounds=len(valid), failed_rounds=len(rows) - len(valid))
        if valid:
            hashes = {r['source_sha256'] for r in reports}
            if len(hashes) != 1:
                raise ValueError('source changed between rounds')
            record.update(event_median_us=median([row['event_us'] for row in valid]),
                          event_minround_us=min(row['event_us'] for row in valid),
                          event_maxround_us=max(row['event_us'] for row in valid),
                          wall_median_us=median([row['wall_us'] for row in valid]),
                          reference_event_median_us=median([row['reference_event_us'] for row in valid]),
                          reference_wall_median_us=median([row['reference_wall_us'] for row in valid]),
                          group_event_p90_us=percentile([v * 1000 for r in reports for v in r['candidate_timing']['event_groups_ms']]),
                          source_sha256=next(iter(hashes)),
                          evaluator_sha256=reports[0]['evaluator_sha256'])
            record['speedup_vs_own_reference'] = record['reference_event_median_us'] / record['event_median_us']
        summary.append(record)
        lookup[task, shape, variant] = (record, valid)
    comparisons = []
    for task, shapes in CASES.items():
        for index, shape in enumerate(shapes):
            candidates = [(key[2], value) for key, value in lookup.items()
                          if key[:2] == (task, shape) and value[0]['successful_rounds'] == 3
                          and value[0]['failed_rounds'] == 0]
            row = dict(task=task, shape='x'.join(map(str, shape)), dtype='FP16' if task in ('softmax','rmsnorm','matmul') else 'FP32',
                       scope='supplementary' if task == 'relu' or index >= 8 else 'required_development')
            if not candidates:
                row['status'] = 'incomplete'
                comparisons.append(row)
                continue
            if task in ('relu', 'add_relu'):
                variant, (selected, values) = candidates[0]
                baseline_values = [r['reference_event_us'] for r in values]
                baseline_wall = median([r['reference_wall_us'] for r in values])
                baseline_name = 'PyTorch eager'
            else:
                baseline_name = 'naive' if task == 'matmul' else 'baseline'
                baseline, values = lookup[task, shape, baseline_name]
                if baseline['successful_rounds'] != 3 or baseline['failed_rounds']:
                    row['status'] = 'incomplete baseline'
                    comparisons.append(row)
                    continue
                baseline_values = [r['event_us'] for r in values]
                baseline_wall = baseline['wall_median_us']
                options = [(label, value) for label, value in candidates if label != baseline_name]
                if not options:
                    row['status'] = 'no correct optimization candidate'
                    comparisons.append(row)
                    continue
                variant, (selected, values) = min(options, key=lambda pair: pair[1][0]['event_median_us'])
            optimized_values = [r['event_us'] for r in values]
            refs = [r['reference_event_us'] for _, (_, values_) in candidates for r in values_]
            baseline_us, optimized_us = median(baseline_values), selected['event_median_us']
            observation = ('difference below 3%; descriptive near-tie' if abs(baseline_us / optimized_us - 1) < 0.03 else
                           'candidate faster; round ranges separate' if max(optimized_values) < min(baseline_values) else
                           'candidate slower; round ranges separate' if min(optimized_values) > max(baseline_values) else
                           'round ranges overlap; uncertain')
            row.update(status='ok', baseline_variant=baseline_name, optimized_variant=variant,
                       baseline_event_us=baseline_us, optimized_event_us=optimized_us,
                       pytorch_event_us=median(refs), baseline_wall_us=baseline_wall,
                       optimized_wall_us=selected['wall_median_us'],
                       baseline_over_optimized=baseline_us / optimized_us,
                       pytorch_over_optimized=median(refs) / optimized_us,
                       observation=observation,
                       selection='posthoc best of four MatMul candidates' if task == 'matmul' else 'predefined candidate')
            comparisons.append(row)
    return summary, comparisons


def geometric(values):
    return math.exp(sum(math.log(v) for v in values) / len(values))


def table(headers, rows):
    clean = lambda value: str(value).replace('|', '\\|').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join('---' for _ in headers) + ' |'] +
                     ['| ' + ' | '.join(clean(v) for v in row) + ' |' for row in rows])


def profile_summary(output):
    profile = output / 'profile'
    jobs = json.loads((profile / 'jobs.json').read_text(encoding='utf-8'))
    records = []
    for job in jobs:
        if job['tool'] != 'nsys':
            continue
        task, variant = job['task'], job['variant']
        stem = task + '-' + variant
        stats = profile / ('stats-' + stem + '_cuda_gpu_kern_sum.csv')
        record = dict(task=task, variant=variant, nsys_returncode=job['returncode'])
        if stats.exists():
            rows = list(csv.DictReader(stats.open(encoding='utf-8-sig', newline='')))
            record.update(kernels_per_call=sum(int(r['Instances']) for r in rows) / 5,
                          kernel_names='; '.join(r['Name'] for r in rows), nsys_source=stats.name)
        details = profile / ('ncu-' + stem + '.metrics.csv')
        raw = profile / ('ncu-' + stem + '.raw.csv')
        if details.exists():
            rows = list(csv.DictReader(details.open(encoding='utf-8-sig', newline='')))
            def value(name, unit=False):
                matches = [r for r in rows if r.get('Metric Name') == name]
                if not matches:
                    return 'missing'
                match = matches[0]
                return match['Metric Value'] + (' ' + match['Metric Unit'] if unit else '')
            record.update(registers_per_thread=value('Registers Per Thread'),
                          dynamic_shared=value('Dynamic Shared Memory Per Block', True),
                          static_shared=value('Static Shared Memory Per Block', True),
                          theoretical_occupancy_pct=value('Theoretical Occupancy'),
                          achieved_occupancy_pct=value('Achieved Occupancy'),
                          compute_throughput_pct=value('Compute (SM) Throughput'),
                          dram_throughput_pct=value('DRAM Throughput'), ncu_source=details.name)
        else:
            record['ncu_missing_reason'] = 'reference: nsys only' if variant == 'reference' else 'capture/export unavailable'
        if raw.exists():
            rows = list(csv.DictReader(raw.open(encoding='utf-8-sig', newline='')))
            data = next(r for r in rows if r['ID'].isdigit())
            record.update(
                barrier_stall_ratio=data.get('smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio', 'missing'),
                long_scoreboard_stall_ratio=data.get('smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio', 'missing'),
                raw_metric_source=raw.name)
        records.append(record)
    return records


def plot_speedups(output, comparisons, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)
    shapes = ['x'.join(map(str, shape)) for shape in CASES['softmax']]
    for task, color in [('reduce_sum', '#2166ac'), ('softmax', '#762a83'), ('rmsnorm', '#d86d21')]:
        values = {r['shape']: r['baseline_over_optimized'] for r in comparisons
                  if r['task'] == task and r['status'] == 'ok'}
        axes[0].plot(range(len(shapes)), [values[s] for s in shapes], 'o-', label=task, color=color)
    axes[0].set_xticks(range(len(shapes)), shapes)
    axes[0].set_title('Reduction kernels: baseline / warp (higher is faster)')
    axes[0].set_xlabel('Rows x columns (categorical cases)')
    matrices = ['x'.join(map(str, shape)) for shape in CASES['matmul']]
    lookup = {(r['input_shape'], r['variant']): r['event_median_us'] for r in summary if r['task'] == 'matmul'}
    for variant, color in [('shared16','#2166ac'),('tuned16-b256','#762a83'),
                           ('tuned16-b128','#d86d21'),('tuned32-b256','#218739')]:
        axes[1].plot(range(len(matrices)), [lookup[s,'naive']/lookup[s,variant] for s in matrices],
                     'o-', label=variant, color=color)
    axes[1].set_xticks(range(len(matrices)), matrices, rotation=30, ha='right', fontsize=8)
    axes[1].set_title('MatMul: naive / candidate; all candidates retained')
    axes[1].set_xlabel('M x K x N (categorical cases)')
    for axis in axes:
        axis.axhline(1, color='#555555', linewidth=1, linestyle='--')
        axis.set_ylabel('Speedup ratio')
        axis.grid(axis='y', alpha=0.2)
        axis.legend(loc='best')
    fig.suptitle('RTX 5090 normal CUDA Event timing | 3 rounds | development observations', fontsize=13)
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    fig.savefig(figures / 'normal-speedups.png', dpi=160)
    plt.close(fig)


def render(output, manifest, summary, comparisons, profiles):
    relative = Path(os.path.relpath(output, ROOT / 'week5_matmul_profile')).as_posix()
    link = lambda name, label: f'[{label}]({relative}/{name})'
    f = lambda value: f'{value:.3f}'
    pmap = {(p['task'], p['variant']): p for p in profiles}
    parts = [
        '# 算子基线与优化实测报告\n',
        '> 2026-11-23；执行者：助手。用户授权本轮先批量实验，再逐项手动复现。本文为RTX 5090开发实验报告，不代表用户已掌握、HCU正式验收或Agent方法有效性。\n',
        '## 1. 先读结论\n',
        f"本轮正常计时共{manifest['counts']['total']}次，成功{manifest['counts']['ok']}次，失败{manifest['counts']['failed']}次；包含52个算子—形状组合、124个实现配置—形状组合，每个配置3轮。五组基础任务各覆盖8个规定开发形状，MatMul另保留原有4个学习形状，ReLU作为补充。\n",
        'Add+ReLU的融合收益明确；Softmax在部分形状有明显warp收益，小形状/其他形状不能一概而论；ReduceSum的主要收益集中在行多列短的组合；RMSNorm换成warp后总体接近持平；MatMul共享/联合配置的收益随形状变化，较大输入仍有慢于本轮PyTorch参考的情况。下面所有无收益与退化行均保留。\n',
    ]
    overview = []
    for task in ('add_relu', 'reduce_sum', 'softmax', 'rmsnorm', 'matmul', 'relu'):
        rows = [r for r in comparisons if r['task'] == task and r['status'] == 'ok'
                and (r['scope'] == 'required_development' or task == 'relu')]
        overview.append([NAMES[task], len(rows),
                         f(geometric([r['baseline_over_optimized'] for r in rows])),
                         f(geometric([r['pytorch_over_optimized'] for r in rows])),
                         '后验选4个候选中最快者' if task == 'matmul' else
                         ('基线即PyTorch' if task in ('add_relu','relu') else '固定warp候选')])
    parts += [table(['任务', '开发形状数', '基线/候选 GM', 'PyTorch/候选 GM', '候选定义'], overview),
              '\nGM为逐形状比值的几何平均，大于1表示候选更快。MatMul本表只用规定的前8个开发形状，额外4个另列；逐shape选最佳是开发集后验结果，包含搜索选择偏差，不是Agent或未见形状泛化结果。ReLU仅补充；CUDA学习版ReduceSum为FP32。这些数值不能用于宣布BW1000三组1.2倍正式目标已达标。\n',
              '## 2. 本轮覆盖与缺项\n',
              table(['任务', '本轮CUDA状态', '精度/实现范围'], [
                  ['Add+ReLU', '8形状×3轮', 'FP32；PyTorch分离参考与自写融合'],
                  ['ReduceSum', '8形状×2实现×3轮', 'FP32输入/输出；共享树与warp'],
                  ['Softmax', '8形状×2实现×3轮', 'FP16输入输出、FP32统计；baseline与修复后warp'],
                  ['RMSNorm', '8形状×2实现×3轮', 'FP16输入输出、FP32统计、gamma、eps=1e-5'],
                  ['MatMul', '12形状×5实现×3轮', 'FP16输入输出、FP32累加；朴素/共享/3种联合配置'],
                  ['LayerNorm', '未实现、未测', '当前统一入口无独立reference及候选，不能用RMSNorm替代'],
                  ['MatMul+Bias+SiLU', '未实现、未测', '尚缺可执行正式参考、分离基线及统一精度审阅'],
                  ['Residual+RMSNorm', '未实现、未测', '尚缺可执行分离基线及残差舍入契约接入'],
                  ['ReLU（补充）', '8形状×3轮', 'FP32；自写单元素线程实现与PyTorch'],
              ]),
              '\nDCU/HCU入口已确认是`ubuntu@62.234.219.72`，但本轮免交互SSH返回`Permission denied (publickey,password)`，没有取得新的HCU实测结果。'
              + link('../dcu-auth.log', '认证阻塞记录') + '保留实际工具返回。2026-11-12历史G1/G2资料仍保留，不能改标成本轮结果。L40正式独立对照未在本轮运行。没有运行付费live模型、DSH或Agent搜索；全部候选由预先固定的清单枚举。\n',
              '## 3. 环境、版本与测量口径\n',
              f"设备RTX5090，PyTorch `{manifest['torch']}`，PyTorch运行库CUDA `{manifest['cuda']}`；nvcc版本见manifest（本机12.9），驱动查询见下方。默认TF32开关为`{manifest['matmul_allow_tf32']}`，float32 matmul precision为`{manifest['float32_matmul_precision']}`。\n",
              '```text\n' + manifest['before']['gpu']['stdout'].strip() + '\n```\n',
              f"`CC={manifest['env']['CC']}`，`CXX={manifest['env']['CXX']}`，目标架构`{manifest['env']['TORCH_CUDA_ARCH_LIST']}`，扩展使用`-O2 -lineinfo`。未提交源码以SHA256及sources快照约束，不只依赖Git分支名。\n",
              '- 固定seed=17，每个候选先通过原检查器，再在指定shape比较数值、输入保护和重复一致性，正确后才计时。\n'
              '- 每轮预热10次，每组50次，共5组。Event与wall都保存5个组均值；不是250个逐次样本。组均值p90不等于单次调用p90；逐次计时S02b仍待单独实现。\n'
              '- 每个配置3轮；候选清单按正序、逆序、正序执行。同一次CLI内部仍先测candidate再测reference，尚未做到组间完全交替。\n'
              '- 含必要输出分配和包装；编译/加载单列。Event是stream事件区间摊销值，不宣称纯kernel时长。Profiler在372次正常计时结束后独立执行。\n'
              '- 表中实现时间是3个轮中位数再取中位数；PyTorch列是该shape所有配套参考轮中位数的中位数。每次严格配套的参考/候选比值仍在原JSON中。\n'
              '- 为避免把极小差值写成收益，低于3%的差异统一标接近；这是保守展示规则，不是导师验收阈值，也不是已校准的平台噪声界。更大差异还检查3轮观测范围是否重叠；范围不是统计置信区间。\n'
              '- 共享设备空闲快照不证明全时段独占，所有结果均为开发观测；最终验收须冻结测试集、策略和独立复测。\n',
              '参考表达式：ReLU为`torch.relu(x)`；Add+ReLU为`torch.relu(a+b)`；ReduceSum为`sum(x,dim=-1,keepdim=True)`；Softmax为`softmax(x.float()).half()`；RMSNorm为FP32输入/gamma上的rms_norm后转FP16；MatMul为`(A.float() @ B.float()).half()`。尤其不能把后者等同直接FP16厂商GEMM性能。\n',
              link('manifest.json', '完整环境与协议manifest') + '；' + link('sources', '本轮源码快照') + '；' + link('raw-groups.csv', '7440行原始分组计时CSV') + '。\n',
              '## 4. 正确性与同步检查\n',
              '最终64项统一回归全部通过：原有54项、新增实验调度/报告统计8项、新增GPU边界2项。两个GPU边界测试方法共覆盖192个特殊输入组合：2个算子×8形状×2种子×3种输入分布×2实现。Softmax包含全零、大偏移与尖峰，另检查非负和行概率和；RMSNorm包含全零、近零与随机gamma，零输入严格为零。保持既有数值比较容差，没有为通过而放宽。\n',
              '三个warp候选通过独立racecheck和synccheck，原始工具摘要均为零错误。这只覆盖当前实际运行用例，不构成所有输入证明。Softmax旧版曾普通检查通过但racecheck报告4条竞争，现已在读取行最大值后增加“读完再覆盖”的块屏障。本轮使用修复版，旧warp性能记录只作为历史，不混入本表。\n',
              link('regression-final.log', '64项最终回归日志') + '；' + link('boundaries.log', '特殊输入测试日志') + '；' + link('racecheck-native.log', 'racecheck原始摘要') + '；' + link('synccheck-native.log', 'synccheck原始摘要') + '。\n',
              '## 5. 各算子基线与优化对照\n',
              '本节时间均为正常Event微秒，B/O=基线时间/候选时间。每一行均通过本轮检查。wall、组均值p90、三轮范围及逐候选结果见CSV。\n',
    ]
    if (output / 'figures/normal-speedups.png').exists():
        parts += [f'![各形状正常计时加速比]({relative}/figures/normal-speedups.png)\n',
                  '横轴是离散开发用例，不是连续规模；虚线1表示持平。图中使用全部候选与正常计时，没有混入Profiler时间。\n']
    notes = {
        'add_relu': '基线是PyTorch相加与ReLU分离执行；候选将两步放在同一个CUDA kernel。理想源码逻辑访问由20N字节变为12N字节，少一次中间张量写回/读取和一次启动；这些字节是推导，不是DRAM实测。',
        'reduce_sum': '共享树改为warp shuffle，再跨warp合并。block=256时块屏障由9次降为1次，用户共享存储由1024字节变为128字节；输入读取与输出形状保持不变。收益集中在4096×256，其他多个形状接近持平或微退化。',
        'softmax': '只改变max/sum归约组织，输入仍在源码三个阶段读取、指数仍在求和与写回阶段计算。共享树的18次块屏障改为修复后的5次，用户共享存储由2048字节变为128字节。不得把这次归约优化说成已实现输入缓存或消除指数重算。',
        'rmsnorm': '平方和归约改用warp，块屏障9→2、用户共享存储1024→128字节，但gamma读取、平方与归一化写回等工作仍在。总体接近持平是本轮重要负结果，不能因已换shuffle就宣称优化成功。',
        'matmul': '基线为朴素每线程一个输出；候选为固定共享分块及3种联合配置。固定版shared16使用FP16共享tile；联合版使用FP32共享tile、加载时转换、循环展开及可配置每线程输出。多个因素同时变化，表中收益是综合配置效果。',
        'relu': '没有新增独立算法优化：这里只比较现有每线程一个元素的自写CUDA与PyTorch eager，作为补充覆盖。大N出现退化，不能把所有自写CUDA都称为更快。',
    }
    for task in ('add_relu','reduce_sum','softmax','rmsnorm','matmul','relu'):
        source_name = 'advanced_cuda.cu' if task in ('softmax','rmsnorm','matmul') else 'cuda_ops.cu'
        functions = dict(add_relu='add_relu_kernel',reduce_sum='reduce_sum_kernel / reduce_sum_warp_kernel',
                         softmax='softmax_kernel / softmax_warp_kernel',rmsnorm='rmsnorm_kernel / rmsnorm_warp_kernel',
                         matmul='matmul_kernel / matmul_tiled_kernel / matmul_tuned_kernel',relu='relu_kernel')
        parts += [f'### {NAMES[task]}\n',
                  f'源码：[{source_name}](../exercises/{source_name})，函数`{functions[task]}`。\n',
                  notes[task] + '\n']
        rows = [r for r in comparisons if r['task'] == task]
        cells = []
        for row in rows:
            if row['status'] != 'ok':
                cells.append([row['shape'], row['status'], '—','—','—','—'])
                continue
            judgment = ('接近' if 'near-tie' in row['observation'] else
                        '不确定' if 'overlap' in row['observation'] else
                        '较快' if 'faster' in row['observation'] else '较慢')
            cells.append([row['shape'], row['optimized_variant'], f(row['baseline_event_us']),
                          f(row['optimized_event_us']), f(row['pytorch_event_us']),
                          f(row['baseline_over_optimized']) + ' / ' + judgment])
        parts += [table(['shape（矩阵为M×K×N）','候选','基线 μs','候选 μs','PyTorch μs','B/O及描述'],cells), '\n']
        if task == 'matmul':
            matrices = []
            for shape in CASES['matmul']:
                available = [r for r in summary if r['task']=='matmul' and r['input_shape']=='x'.join(map(str,shape))]
                values = {r['variant']:r for r in available}
                matrices.append(['x'.join(map(str,shape))] + [f(values[v]['event_median_us']) if values[v].get('successful_rounds')==3 else '失败/不完整'
                    for v in ('naive','shared16','tuned16-b256','tuned16-b128','tuned32-b256')])
            parts += ['完整5候选时间如下，避免只展示后验最快者：\n',
                      table(['M×K×N','naive','shared16','T16/B256','T16/B128','T32/B256'], matrices),
                      '\n后三列每线程输出数分别是1、2、4，已真正覆盖多输出配置；其中T16/B256不能称为多输出优化。改变block或tile也改变并行组织、共享存储和工作组数，尚未单独隔离“寄存器复用”的净收益。\n']
    parts += [link('comparison.csv','逐shape比较CSV') + '；' + link('summary.csv','全部124个配置汇总CSV') + '；' + link('runs.csv','372次运行与成本CSV') + '。\n',
              '## 6. Profiler证据：哪些事实支持解释\n',
              'Nsight Systems2025.1.3在cudaProfilerApi限定区间捕获5次调用；Nsight Compute2025.2分别采一个代表kernel，包含LaunchStats、Occupancy、SpeedOfLight、MemoryWorkloadAnalysis和WarpStateStats。本轮51个采集/统计作业成功；Profiler耗时与其测得时长均不进入第5节排名。\n']
    launches = []
    for task in ('relu','add_relu','reduce_sum','softmax','rmsnorm','matmul'):
        variant = dict(relu='cuda',add_relu='fused',reduce_sum='warp',softmax='warp',rmsnorm='warp',matmul='tuned16-b256')[task]
        launches.append([NAMES[task], pmap[task,'reference'].get('kernels_per_call','缺失'),
                         pmap[task,variant].get('kernels_per_call','缺失')])
    parts += [table(['任务','声明的PyTorch参考kernel/调用','自写候选kernel/调用'],launches),
              '\nSoftmax参考的3次启动对应两次精度转换与Softmax；RMSNorm参考4次；本次MatMul参考5次，nsys还观察到SGEMM与split-K合并及转换kernel。不同平台/形状可能改变库内核选择。这些实际启动数支持融合/包装成本分析，但一个kernel并不保证比多个库kernel更快。\n']
    resources = []
    stalls = []
    for p in profiles:
        if p['variant']=='reference':
            continue
        resources.append([NAMES[p['task']]+'/'+p['variant'], p.get('registers_per_thread','缺失'),
                          p.get('dynamic_shared','缺失'),p.get('static_shared','缺失'),
                          p.get('achieved_occupancy_pct','缺失')])
        if p['task'] in ('softmax','rmsnorm','reduce_sum'):
            stalls.append([p['task']+'/'+p['variant'],p.get('compute_throughput_pct','缺失'),
                           p.get('dram_throughput_pct','缺失'),p.get('barrier_stall_ratio','缺失'),
                           p.get('long_scoreboard_stall_ratio','缺失')])
    parts += ['资源采样：归约代表shape=[512,4096]；MatMul=[256,2048,256]；逐元素N=1048576。下表共享内存仅列用户动态/静态部分，驱动额外保留见原CSV；Kbyte显示沿用工具单位，不擅自转换。\n',
              table(['算子/版本','寄存器/线程','动态共享/块','静态共享/块','实测occupancy %'],resources), '\n',
              table(['算子/版本','SM吞吐 %','DRAM吞吐 %','barrier等待ratio','long-scoreboard等待ratio'],stalls),
              '\n等待ratio的原始字段分别是`smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`与`smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`。它们按issue-active归一化，既不是总时长占比，也不能直接与正常Event时间相乘。每个代表kernel只采一次，不能推广全部shape。\n',
              '- **Softmax：**寄存器32→28，共享存储显著减少，barrier ratio约0.736→0.456，与同步优化方向一致；512×4096正常时间8.220→6.206μs。long-scoreboard约5.181→5.814，没有随之降低，说明并非所有成本都改善；不能将全部收益定量归因于一个指标。\n'
              '- **RMSNorm：**barrier ratio约0.529→0.332，但寄存器仍为26，long-scoreboard约29.905→31.431，实测occupancy约47.21%→46.15%；512×4096正常时间几乎相同。证据支持“减少同步没有消除其余主要等待”的解释；long-scoreboard不只代表DRAM，仍需更细缓存/指令实验才能锁定具体访存来源。\n'
              '- **ReduceSum：**代表512×4096的barrier ratio并未降低（约2.309→2.557），long-scoreboard约38.150→50.677，正常时间也接近。源码少了屏障不等于硬件等待指标必然降低；4096×256的1.49倍收益属于另一个shape，不能拿本次代表Profile冒充它的直接因果证据。\n'
              '- **MatMul：**固定shared16为FP16共享tile，联合T16为FP32共享tile，用户共享存储从约1KB变为2KB，T32约8KB。固定版寄存器60，联合T16/B256为38，其他两个联合配置40；实测occupancy分别约25%、12.54%、16.67%，并非越高越快。tile同时改变复用和grid数量，多输出本身不能独立解释全部收益。\n'
              '- **ReLU与Add+ReLU：**前者两条路径均1个kernel，大规模自写实现仍退化；后者2→1启动并消除全局中间量，收益在8个shape均出现。逻辑字节量与硬件DRAM计数保持区别，不能只用源级字节/时间宣称实际显存带宽。\n',
              link('profile-summary.csv','Profiler规范化摘要CSV') + '；' + link('profile/jobs.json','51个采集/统计作业及命令') + '；' + link('profile','原始nsys/ncu报告、详细指标与raw指标CSV') + '。\n',
              '## 7. 手动复现：每次只选一条\n',
              '在202打开工程根目录。下面命令是阅读报告后的个人任务，先正确性，再逐个版本正常计时，再单独Profile；不要一次整章粘贴。手动结果使用user-前缀新文件，不覆盖本轮raw目录；再次复测需另给独立观测路径。\n']
    manual = {
        'relu': [('relu', '--n 1048576 --block 256')],
        'add_relu': [('add_relu','--n 1048576 --block 256')],
        'reduce_sum': [('reduce_sum','--rows 4096 --n 256 --block 256'),('reduce_sum_warp','--rows 4096 --n 256 --block 256')],
        'softmax': [('softmax','--rows 512 --n 4096 --block 256'),('softmax_warp','--rows 512 --n 4096 --block 256')],
        'rmsnorm': [('rmsnorm','--rows 512 --n 4096 --block 256'),('rmsnorm_warp','--rows 512 --n 4096 --block 256')],
        'matmul': [('matmul','--m 256 --k 2048 --out-n 256 --block 256'),('matmul_tiled','--m 256 --k 2048 --out-n 256 --block 128 --tile 16')],
    }
    for task, commands in manual.items():
        parts.append(f'**{NAMES[task]}**：源码`exercises/{"advanced_cuda.cu" if task in ("softmax","rmsnorm","matmul") else "cuda_ops.cu"}`。\n')
        for index,(entry, flags) in enumerate(commands,1):
            parts.append('```bash\nbash scripts/run_gpu.sh -m operator_bench.benchmark --target exercises --task '
                         +entry+' '+flags+' --timing-metric event --output results/learning/10_operator_comparison/manual/user-'
                         +task+'-'+str(index)+'.json\n```\n')
    parts += ['单项Profile准备工具为`exercises/profile_one.py`，例如只采Softmax warp：\n',
              '```bash\n/usr/local/cuda-12.9/bin/nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop -o temp/user-softmax-warp bash scripts/run_gpu.sh -m exercises.profile_one --task softmax --variant warp --rows 512 --n 4096 --iterations 5\n```\n',
              '本轮批量工具是`exercises/operator_comparison.py`，用于复现已理解流程；报告重算工具是`exercises/operator_report.py`。它们调用既有benchmark，不替学生完成源码阅读和单因素实验。\n',
              '## 8. 接下来如何承接毕设\n',
              '1. 用户逐项复现：从修复版Softmax正确性和同shape基线/warp正常计时开始，对照本报告；不把助手跑完改写成本人掌握。\n'
              '2. 单独完成逐次Event采样S02b，保存真正逐次数据及p90；现有历史组均值不重新标成逐次。\n'
              '3. 将复现中的Profile事实写成优化假设，再亲手改一项源码并复测；RMSNorm不加速和ReLU退化都可作有效研究案例。\n'
              '4. 补LayerNorm和两组融合的正式参考/分离基线；确认共享任务ID与精度契约，当前缺项不能勾完成。\n'
              '5. 恢复DCU登录后复用`/home/ubuntu/hlk`，重入验证并扩展正式任务；CUDA结果不代替HCU实测。之后再完成受限live、融合结构、有限预算搜索和L40独立对照。\n',
              '## 9. 数据与结论的适用范围\n',
              '三轮正常结果、特殊输入和代表Profile是可复核开发证据。未完成隐藏测试隔离、HCU正式任务、全部形状硬件采样、同学独立复跑或方法统计验收。MatMul逐shape后验最优不代表通用选择器，未实现任务不填合成时间；失败/退化不删除。\n',
              f"CUDA主源码SHA256：`{manifest['source_hashes']['exercises/cuda_ops.cu']}`；复杂算子源码SHA256：`{manifest['source_hashes']['exercises/advanced_cuda.cu']}`；评价器SHA256：`{manifest['source_hashes']['operator_bench/benchmark.py']}`。\n",
              '所有表均可从raw JSON/CSV重算，Profiler原始值另存；复现优先使用本轮sources快照和manifest记录的环境。\n']
    return '\n'.join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--plot', action='store_true', help='optional matplotlib reading figure')
    args = parser.parse_args()
    output, report = args.input_dir.resolve(), args.report.resolve()
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    if not manifest.get('complete'):
        parser.error('normal measurements are incomplete')
    derived = {'reading_report': report,
               **{name: output / name for name in ('summary.csv', 'comparison.csv',
                                                    'profile-summary.csv', 'coverage.csv')}}
    if args.plot:
        derived['normal_speedups'] = output / 'figures/normal-speedups.png'
    for name, path in derived.items():
        if path.exists() and manifest.get('derived_outputs', {}).get(name) != hashlib.sha256(path.read_bytes()).hexdigest():
            parser.error('existing derived file has unrecorded edits; preserve and reconcile: ' + str(path))
    summary, comparisons = aggregate(output)
    profiles = profile_summary(output)
    csv_write(output / 'summary.csv', summary)
    csv_write(output / 'comparison.csv', comparisons)
    csv_write(output / 'profile-summary.csv', profiles)
    coverage = [dict(task=task, platform='RTX5090-CUDA', status='measured',
                     shapes=len(CASES[task]), rounds=3, executor='assistant',
                     student_reproduced='not implied',
                     formal_hcu_eligible=False) for task in CASES]
    coverage += [dict(task=task, platform='CUDA/HCU', status='not implemented',
                      shapes=0, rounds=0, executor='none')
                 for task in ('layernorm', 'matmul_bias_silu', 'residual_rmsnorm')]
    coverage.append(dict(task='HCU current run', platform='BW1000',
                         status='blocked: SSH authentication denied', shapes=0, rounds=0,
                         executor='none'))
    csv_write(output / 'coverage.csv', coverage)
    if args.plot:
        plot_speedups(output, comparisons, summary)
    report.write_text(render(output, manifest, summary, comparisons, profiles), encoding='utf-8')
    post_sources = ('exercises/profile_one.py', 'exercises/collect_operator_profiles.py',
                    'exercises/operator_report.py', 'tests/test_operator_comparison.py',
                    'tests/test_operator_report.py', 'tests/test_operator_boundaries_cuda.py')
    manifest['post_source_hashes'] = {}
    for name in post_sources:
        source = ROOT / name
        manifest['post_source_hashes'][name] = hashlib.sha256(source.read_bytes()).hexdigest()
        (output / 'sources' / name.replace('/', '__')).write_bytes(source.read_bytes())
    manifest['derived_outputs'] = {**manifest.get('derived_outputs', {}),
                                  **{name: hashlib.sha256(path.read_bytes()).hexdigest()
                                     for name, path in derived.items()}}
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(report=str(report), configuration_shapes=len(summary),
                          task_shapes=len(comparisons), profile_cases=len(profiles)), ensure_ascii=False))


if __name__ == '__main__':
    main()
