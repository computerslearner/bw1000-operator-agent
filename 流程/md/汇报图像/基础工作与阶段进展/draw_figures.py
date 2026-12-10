"""Report illustrations. Read existing local evidence; never launch a device/model job.

Run with the bundled Python, then render the emitted SVGs with sharp.
PNG and SVG are paired publication assets; the original evidence stays in place.
"""
from pathlib import Path
import csv
import html

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
INK = '#173047'
MUTED = '#62758A'
TEAL = '#087F83'
PURPLE = '#7364AD'
GRAY = '#B8C4D1'


def text(x, y, value, size=26, fill=INK, weight=400, anchor='start'):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{html.escape(str(value))}</text>'


def base(w, h, title, subtitle):
    return [f'''<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
    <defs>
      <linearGradient id="orb" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#0F9698"/><stop offset="1" stop-color="#425A9C"/></linearGradient>
      <linearGradient id="wash"><stop stop-color="#E3F3F2"/><stop offset="1" stop-color="#F0EDF8"/></linearGradient>
      <filter id="shadow" x="-40%" y="-40%" width="180%" height="180%"><feDropShadow dx="0" dy="8" stdDeviation="13" flood-color="#244B62" flood-opacity=".09"/></filter>
      <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M 1 1 L 8 5 L 1 9" fill="none" stroke="#879CAF" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></marker>
      <marker id="return" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M 1 1 L 8 5 L 1 9" fill="none" stroke="#7364AD" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></marker>
    </defs>
    <rect width="{w}" height="{h}" rx="25" fill="#F9FBFD"/>
    <g font-family="Microsoft YaHei, SimHei, sans-serif">''',
            text(65, 70, title, 37, weight=700), text(65, 112, subtitle, 22, MUTED)]


def save(name, parts):
    (OUT / (name + '.svg')).write_text('\n'.join(parts + ['</g></svg>']), encoding='utf-8')


def roadmap():
    p = base(1600, 540, '我的毕设路线 · 五个阶段', '本次汇报聚焦基础建设与生成、评测、修改的最小闭环')
    p += ['<path d="M 150 262 C 270 215 350 308 475 262 C 590 215 670 308 800 262 C 925 215 1005 308 1125 262 C 1250 215 1330 308 1450 262" fill="none" stroke="#DEE6EF" stroke-width="8" stroke-linecap="round"/>',
          '<path d="M 150 262 C 270 215 350 308 475 262" fill="none" stroke="#0C8B8D" stroke-width="8" stroke-linecap="round"/>']
    entries = [(150, '01', '环境与评测基础', '开发底座已具备', TEAL),
               (475, '02', '生成与优化闭环', '本次重点展示', TEAL),
               (800, '03', '核心优化方法', '后续研究重点', MUTED),
               (1125, '04', '扩展与对照实验', '系统验证安排', MUTED),
               (1450, '05', '验收与论文整理', '最终交付目标', MUTED)]
    for x, n, title, sub, color in entries:
        if n == '02':
            p += [f'<circle cx="{x}" cy="262" r="65" fill="#E0F1F0"/>',
                  f'<rect x="{x-87}" y="158" width="174" height="38" rx="19" fill="#DCEFED"/>',
                  text(x, 185, '当前汇报定位', 21, TEAL, 600, 'middle')]
        p += [f'<circle cx="{x}" cy="262" r="43" fill="{color if n in ("01","02") else "#FFFFFF"}" stroke="{color if n in ("01","02") else "#D5DFE9"}" stroke-width="2"/>',
              text(x, 275, n, 33, '#FFFFFF' if n in ('01','02') else MUTED, 700, 'middle'),
              text(x, 361, title, 26, INK, 600, 'middle'),
              text(x, 404, sub, 22, color, 400, 'middle')]
    p += ['<path d="M 65 459 H 1535" stroke="#E2E9F0"/>',
          text(65, 501, '阶段为汇报归并；深入实验本次不展开。', 21, MUTED),
          text(1535, 501, '依据实施手册阶段 00—15', 21, MUTED, anchor='end')]
    save('01-五阶段路线', p)


def document_icon(cx, cy, code=False):
    p = [f'<g transform="translate({cx-68},{cy-83})">',
         '<path d="M 17 0 H 97 L 136 39 V 154 Q 136 166 123 166 H 16 Q 0 166 0 150 V 17 Q 0 0 17 0 Z" fill="#FFFFFF" stroke="#68859B" stroke-width="3" filter="url(#shadow)"/>',
         '<path d="M 96 1 V 27 Q 96 40 110 40 H 135" fill="#E8F0F6" stroke="#68859B" stroke-width="3"/>']
    if code:
        p += ['<path d="M 48 68 L 29 85 L 48 102 M 88 68 L 107 85 L 88 102 M 77 61 L 62 111" fill="none" stroke="#087F83" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>',
              '<path d="M 28 134 H 107" stroke="#D6E8E9" stroke-width="6" stroke-linecap="round"/>']
    else:
        p += ['<circle cx="30" cy="62" r="5" fill="#0C8B8D"/><path d="M 47 62 H 107 M 28 87 H 107 M 28 112 H 88 M 28 137 H 103" stroke="#92ACBE" stroke-width="5" stroke-linecap="round"/>']
    return p + ['</g>']


def flow():
    p = base(1600, 840, '从任务契约，到 BW1000 上可运行的源码', '大模型负责提出实现；我搭建的工具链负责编译、验证、记录与反馈')
    p += ['<path d="M 175 309 C 335 236 399 236 565 309 S 800 382 965 309 S 1200 236 1375 309" fill="none" stroke="url(#wash)" stroke-width="112" stroke-linecap="round"/>']
    for x1, x2, y in [(278, 452, 295), (677, 855, 321), (1074, 1259, 295)]:
        p += [f'<path d="M {x1} {y} C {x1+50} {y-20} {x2-50} {y-20} {x2} {y}" fill="none" stroke="#879CAF" stroke-width="2.5" marker-end="url(#arrow)"/>']
    p += document_icon(175, 309)
    p += ['<g transform="translate(565,309)">',
          '<circle r="97" fill="#E1EEEE"/><circle r="75" fill="url(#orb)" filter="url(#shadow)"/>',
          '<ellipse rx="46" ry="72" transform="rotate(35)" fill="none" stroke="#C9EBEC" stroke-width="1.5" opacity=".6"/>',
          '<ellipse rx="46" ry="72" transform="rotate(-35)" fill="none" stroke="#C9EBEC" stroke-width="1.5" opacity=".6"/>',
          '<path d="M 0 -46 Q 10 -10 44 0 Q 10 10 0 46 Q -10 10 -44 0 Q -10 -10 0 -46 Z" fill="#F3FFFF"/>',
          '<circle cx="46" cy="-51" r="8" fill="#D2E7B8"/></g>']
    p += document_icon(965, 309, code=True)
    p += ['<g transform="translate(1375,309)">',
          '<circle r="108" fill="#E5EFF8"/>',
          '<rect x="-68" y="-68" width="136" height="136" rx="22" fill="#FFFFFF" stroke="#466684" stroke-width="3" filter="url(#shadow)"/>',
          '<rect x="-44" y="-44" width="88" height="88" rx="12" fill="#E4F3F2"/>']
    for a in (-46,-23,0,23,46):
        p += [f'<path d="M {a} -68 V -84 M {a} 68 V 84 M -68 {a} H -84 M 68 {a} H 84" stroke="#466684" stroke-width="4" stroke-linecap="round"/>']
    for xx in (-21,0,21):
        for yy in (-21,0,21):
            p += [f'<rect x="{xx-5}" y="{yy-5}" width="10" height="10" rx="2" fill="#168689"/>']
    p += ['</g>']
    cols=[(175,'01  任务契约','公式 · 形状 · 精度 · 容差'),
          (565,'02  千问 Qwen3.8','生成 Agent / 优化 Agent'),
          (965,'03  可编辑源码','保存模型原文与候选版本'),
          (1375,'04  实机验证','编译 · 数值检查 · 运行')]
    for x, a, b in cols:
        p += [text(x, 472, a, 28, INK, 700, 'middle'), text(x, 516, b, 21, MUTED, anchor='middle')]
    p += ['<path d="M 1375 555 C 1375 655 1200 670 1030 670 H 760 Q 565 670 565 561" fill="none" stroke="#EAE6F5" stroke-width="32" stroke-linecap="round"/>',
          '<path d="M 1375 555 C 1375 655 1200 670 1030 670 H 760 Q 565 670 565 561" fill="none" stroke="#8174B5" stroke-width="2.6" marker-end="url(#return)"/>',
          '<rect x="765" y="626" width="450" height="86" rx="43" fill="#F9FBFD"/>',
          text(990, 658, '将真实反馈交回模型', 27, PURPLE, 700, 'middle'),
          text(990, 698, '错误定位 · 数值偏差 · 运行耗时', 22, MUTED, anchor='middle'),
          '<circle cx="176" cy="650" r="30" fill="#DFF1EC"/>',
          '<path d="M 161 650 L 172 661 L 193 639" fill="none" stroke="#087F83" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>',
          text(225, 645, '通过后保留', 27, INK, 700), text(225, 683, '源码、验证回执和运行记录', 21, MUTED),
          '<path d="M 65 757 H 1535" stroke="#E2E9F0"/>',
          text(65, 799, '修复后重新验对；优化候选还需比较正常调用。失败或退化时保留原版本。', 23, MUTED)]
    save('02-生成与反馈流程', p)


def results():
    csvpath=ROOT/'学习/第三周任务/算子基线证据/bw1000-01/roofline-six-shapes.csv'
    with csvpath.open(encoding='utf-8-sig',newline='') as f:
        data={r['shape_id']:r for r in csv.DictReader(f)}
    p=base(1600, 780, 'Add + ReLU · BW1000 实际运行结果', 'FP32 登记基线｜完整调用中位数，单位 µs｜数值越小越好')
    p += ['<circle cx="70" cy="173" r="7" fill="#7364AD"/>', text(88,181,'同卡 PyTorch',23,PURPLE),
          '<circle cx="304" cy="173" r="7" fill="#087F83"/>',text(322,181,'已登记 TileLang 实现',23,TEAL)]
    x0=300
    scale=42
    for tick in range(0,21,5):
        xx=x0+tick*scale
        p += [f'<path d="M {xx} 212 V 637" stroke="#E5EBF2" stroke-width="1"/>',text(xx,675,tick,22,MUTED,anchor='middle')]
    for idx,key in enumerate(['A04','A05','A08']):
        row=data[key]; y=249+idx*137
        n=int(row['shape'])
        a=float(row['torch_full_median_us']); b=float(row['candidate_full_median_us'])
        p += [text(66,y+23,f'N = {n:,}',27,INK,600)]
        for v,dy,c in [(a,0,PURPLE),(b,45,TEAL)]:
            p += [f'<rect x="{x0}" y="{y+dy}" width="{v*scale:.3f}" height="28" rx="14" fill="{c}"/>',text(x0+v*scale+17,y+dy+23,f'{v:.2f}',25,c,600)]
        p += [text(1425,y+39,'小规模' if key=='A05' else ('非整除' if key=='A04' else '百万元素'),23,MUTED,anchor='middle')]
    p += ['<path d="M 65 706 H 1535" stroke="#E2E9F0"/>',text(65,750,'同一物理卡 PCI 0000:9e:00.0；登记实现的时延，不代表模型生成源码的性能。',21,MUTED)]
    save('03-AddReLU实机结果',p)


def roofline():
    """Empirical scalar FP32 reference; minimum logical bytes, not DRAM counters."""
    import json
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import FuncFormatter, NullLocator

    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                         'svg.fonttype':'path','font.size':13})
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    with (ROOT/'学习/第三周任务/算子基线证据/bw1000-01/roofline-six-shapes.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    limits=json.loads((ROOT/'学习/第三周任务/设备上限证据/bw1000-01/limits.json').read_bytes())
    assert limits['pci']=='0000:9e:00.0' and limits['fma']['confirmed'] and limits['copy']['confirmed']
    peak=limits['fma']['reference']*1000  # TFLOP/s -> GFLOP/s
    bw=limits['copy']['reference']       # GB/s * FLOP/byte -> GFLOP/s
    fig,ax=plt.subplots(figsize=(13.8,8.3),dpi=200)
    fig.patch.set_facecolor('#F9FBFD');ax.set_facecolor('#F9FBFD')
    fig.subplots_adjust(left=.095,right=.96,top=.79,bottom=.19)
    fig.text(.045,.946,'BW1000 · 同卡 FP32 Roofline 开发参照',fontproperties=font,fontsize=24,weight='bold',color=INK)
    fig.text(.045,.897,'6 个登记基线点｜纵轴采用 hipprof 核活动时间｜双对数坐标',fontproperties=font,fontsize=13,color=MUTED)
    x=np.geomspace(.025,40,500)
    y=np.minimum(peak,bw*x)
    ax.loglog(x,y,color=INK,lw=2.5,zorder=2)
    ax.fill_between(x,.15,y,color='#E7F1F3',alpha=.45,zorder=0)
    ax.set_xlim(.025,40);ax.set_ylim(.15,35000)
    ax.set_xticks([.03,.1,.3,1,3,10,30]);ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
    ax.set_yticks([.2,1,10,100,1000,10000]);ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
    ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(which='major',color='#DDE5ED',lw=.8)
    for spine in ax.spines.values():spine.set_color('#B8C7D4')
    ax.tick_params(colors=MUTED,labelsize=11,length=0,pad=9)
    ax.set_xlabel('算术强度 AI = 运算量 / 最低逻辑字节（FLOP/byte）',fontproperties=font,fontsize=13,labelpad=16,color=INK)
    ax.set_ylabel('核活动吞吐（GFLOP/s）',fontproperties=font,fontsize=13,labelpad=14,color=INK)
    ax.text(.985,.99,f'标量 FP32 实测参照  {peak/1000:.2f} TFLOP/s',transform=ax.transAxes,ha='right',va='top',fontproperties=font,fontsize=12,color=INK,
            bbox={'facecolor':'#F9FBFD','edgecolor':'none','pad':3})
    ax.annotate(f'连续复制有效带宽  {bw:.0f} GB/s',xy=(1.1,bw*1.1),xytext=(.65,4600),fontproperties=font,fontsize=12,color=INK,
                arrowprops={'arrowstyle':'-','color':'#8CA1B3','lw':.9},
                bbox={'facecolor':'#F9FBFD','edgecolor':'none','pad':4})
    labels={
        'A04':('N=1003 · 0.45',(.031,.29)),
        'A05':('N=1024 · 0.53',(.040,1.18)),
        'A08':('N=1048576 · 72.02',(.029,170)),
        'R05':('[1,4097] · 0.85',(.40,1.6)),
        'R06':('[128,4097] · 105.70',(.40,250)),
        'R07':('[4,16384] · 15.75',(.40,15)),
    }
    for row in rows:
        key=row['shape_id'];is_add=key.startswith('A');color=TEAL if is_add else PURPLE
        ai=float(row['algorithm_FLOP_per_byte']);perf=float(row['candidate_GFLOP_s'])
        ax.scatter(ai,perf,s=75,marker='o' if is_add else 'D',color=color,edgecolors='white',linewidths=1.3,zorder=5)
        label,at=labels[key]
        ax.annotate(label,xy=(ai,perf),xytext=at,color=color,fontproperties=font,fontsize=10.5,
                    arrowprops={'arrowstyle':'-','color':color,'lw':.8,'alpha':.65},
                    bbox={'facecolor':'#F9FBFD','edgecolor':'none','pad':2},zorder=6)
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],color=TEAL,marker='o',ls='',markersize=8,label='Add+ReLU · FP32'),
             Line2D([],[],color=PURPLE,marker='D',ls='',markersize=7,label='ReduceSum · FP32')]
    ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(0,1.16),ncol=2,frameon=False,fontsize=12,handletextpad=.5,columnspacing=2)
    fig.text(.045,.055,'同一物理卡 PCI 0000:9e:00.0；字节为算法最低逻辑流量，未采集实际 DRAM 字节。',fontproperties=font,fontsize=11,color=MUTED)
    fig.text(.045,.022,'参考线用于提出待验证的优化方向；图中点为已登记 FP32 实现，与模型生成 FP16 源码分开记录。',fontproperties=font,fontsize=11,color=MUTED)
    fig.savefig(OUT/'04-BW1000-Roofline.png',dpi=200,facecolor=fig.get_facecolor())
    fig.savefig(OUT/'04-BW1000-Roofline.svg',facecolor=fig.get_facecolor())
    plt.close(fig)


def reduce_sum_rounds():
    """Compare both rounds against their own paired parent; show only wall ratios."""
    import json
    import statistics
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D

    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'svg.fonttype':'path'})
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    evidence=ROOT/'学习/第三周任务/算子优化证据/bw1000-01'
    first=json.loads((evidence/'final-summary.json').read_bytes())
    second=json.loads((evidence/'round2/result.json').read_bytes())
    fig,ax=plt.subplots(figsize=(13.8,6.7),dpi=200)
    fig.patch.set_facecolor('#F9FBFD');ax.set_facecolor('#F9FBFD')
    fig.subplots_adjust(left=.205,right=.84,top=.735,bottom=.25)
    fig.text(.045,.935,'ReduceSum · 原版与两轮完整调用对比',fontproperties=font,fontsize=23,color=INK)
    fig.text(.045,.88,'速度比 = 各轮同窗原版 / 候选；大于 1 更快。两轮各自重测 256 列父版。',fontproperties=font,fontsize=12.5,color=MUTED)
    orange='#C66036';purple=PURPLE
    handles=[Line2D([],[],color=TEAL,lw=2,ls='--',label='原版 256 列 = 1.000×'),
             Line2D([],[],color=orange,marker='o',lw=2,label='第一轮 · 128 列'),
             Line2D([],[],color=purple,marker='o',lw=2,label='第二轮 · 512 列')]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.195,.83),ncol=3,frameon=False,fontsize=12,columnspacing=2)
    ax.axvline(1,color=TEAL,ls='--',lw=1.8,zorder=1)
    ax.set_xlim(.35,1.16);ax.set_ylim(-.48,2.48)
    ax.set_xticks([.4,.6,.8,1,1.1]);ax.set_xticklabels(['0.4×','0.6×','0.8×','1.0×','1.1×'])
    ax.set_yticks([2,1,0]);ax.set_yticklabels(['R05  [1,4097]','R06  [128,4097]','R07  [4,16384]'],fontproperties=font)
    ax.tick_params(axis='both',length=0,pad=12,labelsize=12,colors=MUTED)
    ax.grid(axis='x',color='#DDE5ED',lw=.8)
    for spine in ['top','right','left']:ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_color('#B8C7D4')
    for y in [.5,1.5]:ax.axhline(y,color='#E1E8EF',lw=.8)
    for y,key in zip([2,1,0],['R05','R06','R07']):
        sequences=[([w['ratio'] for w in first['rows'][key]['windows']],y+.16,orange,
                    '退化' if key=='R07' else '持平'),
                   ([w['speedup'] for w in second['shapes'][key]['windows']],y-.16,purple,'持平')]
        for vals,yy,color,decision in sequences:
            mid=statistics.median(vals);lo=min(vals);hi=max(vals)
            ax.errorbar(mid,yy,xerr=[[mid-lo],[hi-mid]],fmt='o',color=color,ecolor=color,
                        markersize=8,mec='white',mew=1.3,elinewidth=2.2,capsize=4,zorder=5)
            ax.text(mid+.022,yy,f'{mid:.3f}×',va='center',color=color,fontsize=13,weight='bold')
            ax.text(1.025,yy,decision,transform=ax.get_yaxis_transform(),va='center',fontproperties=font,
                    fontsize=13,color=orange if decision=='退化' else MUTED)
    ax.set_xlabel('完整调用速度比（包含输出分配与同步）',fontproperties=font,fontsize=12.5,color=INK,labelpad=17)
    fig.text(.045,.085,'点为三个窗口速度比的中位数，线段为最小—最大值；不是置信区间。',fontproperties=font,fontsize=11,color=MUTED)
    fig.text(.045,.042,'三窗口 = 首测 + 两次新进程确认；第一轮门槛 3%，第二轮 4.024%。最终保留 256 列原版。',fontproperties=font,fontsize=11,color=MUTED)
    fig.savefig(OUT/'05-ReduceSum两轮完整调用.png',dpi=200,facecolor=fig.get_facecolor())
    fig.savefig(OUT/'05-ReduceSum两轮完整调用.svg',facecolor=fig.get_facecolor())
    plt.close(fig)


def cuda_profile_lessons():
    """Logical traffic is a source calculation; wall time comes from the 202 run."""
    import json
    source = ROOT/'学习/算子优化与Agent实训/results/learning/11_v2_f32/add-relu-current-profile/summary.json'
    record = next(c for c in json.loads(source.read_bytes())['cases'] if c['shape_id']=='A08')
    old_us, new_us = record['wall_reference_us'], record['wall_us']
    speedup = old_us / new_us
    orange = '#BD683F'
    p = base(1600, 840, 'Add+ReLU · 少一份中间结果，少一次内核启动',
             '202 / RTX 5090 · FP32 · N=1,048,576｜上方比较逻辑访问，下方比较正常完整调用')
    p += [text(65, 174, '数据需要搬运多少？', 27, weight=600),
          text(1235, 174, '逻辑字节减少', 24, MUTED)]

    # Equal-width segments each represent one FP32 array access (4N bytes).
    traffic = [('读 A', '#DCEAF5', '#356887'), ('读 B', '#E8E2F4', '#75609B'),
               ('写 T', '#F6E1D5', orange), ('读 T', '#F6E1D5', orange),
               ('写 Y', '#D9EEEA', TEAL)]
    for y, label, sub, segments, total in [
            (224, '分离计算', 'PyTorch · 2 个 kernel', traffic, '20N B'),
            (358, '融合计算', 'CUDA · 1 个 kernel', [traffic[0], traffic[1], traffic[4]], '12N B')]:
        p += [text(65, y+30, label, 29, weight=600), text(65, y+64, sub, 21, MUTED)]
        for i,(name,fill,color) in enumerate(segments):
            x=305+i*150
            p += [f'<rect x="{x}" y="{y}" width="140" height="79" rx="15" fill="{fill}"/>',
                  text(x+70, y+34, name, 25, color, 600, 'middle'),
                  text(x+70, y+62, '4N 字节', 20, color, anchor='middle')]
        p += [text(305+len(segments)*150+13, y+48, total, 29, INK, 600)]
    p += [text(1235, 255, '40%', 61, TEAL, 700),
          text(1235, 294, '省去 T 的写回与重读', 23, MUTED),
          text(1235, 332, '不等同于 DRAM 实测降幅', 20, MUTED),
          text(305, 466, 'T 为中间数组；A、B 的必要读取与 Y 的输出写入仍然保留。', 22, MUTED),
          '<path d="M 65 498 H 1535" stroke="#DFE7EE"/>',
          text(65, 544, '完整调用是否受益？', 27, weight=600)]

    for y,label,value,color in [(591,'分离路径',old_us,orange),(662,'融合路径',new_us,TEAL)]:
        end=305+715*value/old_us
        p += [text(65,y+8,label,25,INK,600),
              f'<path d="M 305 {y} H {end:.3f}" stroke="{color}" stroke-width="19" stroke-linecap="round" opacity=".18"/>',
              f'<circle cx="{end:.3f}" cy="{y}" r="11" fill="{color}"/>',
              text(end+25,y+9,f'{value:.3f} µs',27,color,600)]
    p += [text(1235, 576, '观测速度比', 24, MUTED),
          text(1235, 635, f'{speedup:.3f}×', 50, TEAL, 700),
          text(65, 757, '时间含正常调用与输出分配；Profile 与计时独立采集，未分摊读取、写入和启动的耗时占比。', 22, MUTED),
          text(65, 796, '这是 202 / RTX 5090 的受控源码实验；BW1000 上的机制与收益需要重新验证。', 22, MUTED)]
    save('06-202算子优化积累', p)


if __name__=='__main__':
    roadmap();flow();results();roofline();reduce_sum_rounds();cuda_profile_lessons()
    print('Created six report figures from existing evidence.')
