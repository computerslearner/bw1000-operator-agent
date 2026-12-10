"""One registered task/variant per invocation under frozen numeric and timing rules."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch

from .frozen_evaluate import ROOT,load_binding,archived_inputs,_candidate,_reference
from .benchmark_f32 import _paired_round,_input_hash
from .advanced_f32_reference import configure_cuda_precision
from .fixed_live_conditions import check_runtime

PROTOCOL='configs/frozen_measurement_v2.json'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol_rules():
    return dict(rounds=3,warmup=20,event_samples=50,wall_groups=5,wall_repeats=50,
                scheduling_seed=17,input_seed=2026,primary_metric='wall_group_mean_us',
                aggregation='pooled samples median; Event/wall separate; nearest-rank p90',
                graph_capture=False,profile_feedback=False,shape_order='ascending shape ID',
                timing_scope='normal full call including output and required workspace allocations')


def load_protocol(root=ROOT):
    root=Path(root);p=root/PROTOCOL;c=json.loads(p.read_text(encoding='utf-8'))
    if c.get('status')!='frozen' or c.get('rules')!=protocol_rules():
        raise ValueError('Frozen weekly sampling protocol required')
    if c['registry_sha256']!=sha(root/'configs/tolerances_weekly_v2.json'):
        raise ValueError('Numeric registry changed after measurement registration')
    for name,digest in c['source_sha256'].items():
        if sha(root/name)!=digest:raise ValueError('Measurement source changed: '+name)
    return c,sha(p)


def summarize(values):
    if not values or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in values):
        raise ValueError('Every timing sample must be finite and positive')
    return {'median_us':statistics.median(values),'p90_us':sorted(values)[math.ceil(.9*len(values))-1]}


def select_timing_cases(rows):
    return sorted((r for r in rows if r[0]['case_id'].endswith(('-random-2026','-ordinary-2026'))),
                  key=lambda r:r[0]['case_id'].split('-')[0])


def gate_metadata(report,binding):
    if (report.get('status')!='pass' or report.get('correct') is not True
            or report.get('tolerance_status')!='frozen'
            or report.get('task_id')!=binding['task'] or report.get('variant')!=binding['variant']
            or report.get('registry_sha256')!=binding['registry_sha256']
            or report.get('frozen_version')!=binding['frozen_version']
            or report.get('atol')!=binding['atol'] or report.get('rtol')!=binding['rtol']
            or report.get('numeric_profile')!=binding['numeric_profile']
            or [r['case_id'] for r in report.get('cases',[])]!=[r['case_id'] for r in binding['record']['cases']]
            or any(r['status']!='pass' or any(s['status']!='pass' for s in r.get('stages',[])) for r in report.get('cases',[]))
            or report.get('lifecycle',{}).get('status')!='pass'
            or report.get('lifecycle',{}).get('same_input_addresses') is not True):
        raise ValueError('A matching complete frozen numeric gate is required before timing')


def checked_gate(path,binding):
    path=Path(path).resolve();path.relative_to(binding['root'])
    report=json.loads(path.read_text(encoding='utf-8'));gate_metadata(report,binding)
    from .calibrate_weekly import measure
    for name,digest in report['evaluator_source_sha256'].items():
        if sha(binding['root']/name)!=digest:raise ValueError('Numeric evaluator changed')
    for case in report['cases']:
        artifact=(path.parent/case['artifact']).resolve();artifact.relative_to(path.parent)
        if sha(artifact)!=case['artifact_sha256']:raise ValueError('Numeric evidence changed')
        values=torch.load(artifact,map_location='cpu',weights_only=True)
        if measure(values['candidate'],values['reference'],(binding['atol'],binding['rtol']))['status']!='provisional_pass':
            raise ValueError('Stored numeric outputs do not pass the frozen threshold')
    life=path.parent/report['lifecycle']['artifact']
    if sha(life)!=report['lifecycle']['artifact_sha256']:raise ValueError('Lifecycle evidence changed')
    return {'file':path.relative_to(binding['root']).as_posix(),'sha256':sha(path)}


def _write_csv(path,rounds):
    with path.open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['round','implementation','metric','sample','value_us','total_us'])
        writer.writeheader()
        for i,r in enumerate(rounds):
            for name in ('candidate','reference'):
                for metric,key in [('event','samples_us'),('wall','group_mean_us')]:
                    for j,v in enumerate(r[name][metric][key]):
                        total=r[name][metric]['group_total_us'][j] if metric=='wall' else ''
                        writer.writerow(dict(round=i,implementation=name,metric=metric,sample=j,value_us=v,total_us=total))


@torch.inference_mode()
@torch.autocast(device_type='cuda',enabled=False)
def benchmark(task,variant,gate,output,reference_variant=None,reference_gate=None):
    output=Path(output).resolve()
    if output.exists() or output.parent.exists():raise FileExistsError('Use a new observation directory')
    started=time.perf_counter();protocol,protocol_sha=load_protocol()
    b=load_binding(task,variant);approval=checked_gate(gate,b)
    reference_approval=None
    if reference_variant is not None:
        other=load_binding(task,reference_variant)
        reference_approval=checked_gate(reference_gate,other)
    runtime=check_runtime({'runtime':protocol['runtime']})
    precision=configure_cuda_precision()
    if torch.cuda.is_current_stream_capturing():raise ValueError('Graph capture is not permitted')
    fn=_candidate(task,variant)
    ref=_candidate(task,reference_variant) if reference_variant is not None else _reference(task)
    rows=select_timing_cases(list(archived_inputs(b)))
    expected=3 if task in ('OP05','OP07','OP08') else 8
    if len(rows)!=expected:raise ValueError('Ordinary timing shape coverage differs')
    output.parent.mkdir(parents=True)
    shapes={};scheduler=random.Random(17)
    for case,cpu_args in rows:
        sid=case['case_id'].split('-')[0];args=tuple(t.to('cuda') for t in cpu_args)
        candidate=lambda:fn(*args)
        reference=lambda:ref(*args)
        torch.cuda.synchronize()
        rounds=[_paired_round(candidate,reference,scheduler) for _ in range(3)]
        timing={}
        for name in ('candidate','reference'):
            event=[v for r in rounds for v in r[name]['event']['samples_us']]
            wall=[v for r in rounds for v in r[name]['wall']['group_mean_us']]
            timing[name]={'event_single_us':summarize(event)['median_us'],
                'event_p90_us':summarize(event)['p90_us'],'wall_group_mean_us':summarize(wall)['median_us'],
                'wall_group_p90_us':summarize(wall)['p90_us']}
        data={'task_id':task,'variant':variant,'shape_id':sid,'shape':list(args[0].shape),
              'numeric_profile':b['numeric_profile'],'tolerance_status':'frozen',
              'input_sha256':_input_hash(args),'input_artifact':str((b['owner']/case['artifact']).relative_to(ROOT)).replace('\\','/'),
              'input_artifact_sha256':case['artifact_sha256'],'timing':timing,'rounds':rounds,
              'reference_kind':'registered_baseline' if reference_variant else 'same_device_pytorch',
              'reference_variant':reference_variant,'protocol_id':protocol['protocol_id'],'protocol_sha256':protocol_sha}
        path=output.parent/(sid.lower()+'.json');path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        csv_path=path.with_suffix('.csv');_write_csv(csv_path,rounds)
        shapes[sid]={'correct':True,'status':'pass','wall_us':timing['candidate']['wall_group_mean_us'],
            'event_us':timing['candidate']['event_single_us'],'reference_wall_us':timing['reference']['wall_group_mean_us'],
            'reference_event_us':timing['reference']['event_single_us'],
            'wall_speedup':timing['reference']['wall_group_mean_us']/timing['candidate']['wall_group_mean_us'],
            'event_speedup':timing['reference']['event_single_us']/timing['candidate']['event_single_us'],
            'input_sha256':data['input_sha256'],'file':path.name,'sha256':sha(path),
            'csv':csv_path.name,'csv_sha256':sha(csv_path)}
    if load_protocol()[1]!=protocol_sha:raise ValueError('Protocol changed during sampling')
    result={'status':'pass','correct':True,'task_id':task,'variant':variant,'shapes':shapes,
        'numeric_profile':b['numeric_profile'],'tolerance_status':'frozen','protocol_id':protocol['protocol_id'],
        'protocol_sha256':protocol_sha,'registry_sha256':b['registry_sha256'],'validation':approval,
        'reference_kind':'registered_baseline' if reference_variant else 'same_device_pytorch',
        'reference_variant':reference_variant,'reference_validation':reference_approval,
        'runtime':runtime,'precision_settings':precision,'weekly_protocol_conformant':True,
        'graduation_formal_evidence':False,'profile_collected':False,'graph_capture':False,
        'elapsed_seconds':time.perf_counter()-started,'model_requests':0,
        'evidence_scope':'weekly frozen-protocol measurement on shared development server; no stable-gain claim'}
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=['OP%02d'%i for i in range(1,9)],required=True)
    p.add_argument('--variant',required=True);p.add_argument('--validation',required=True)
    p.add_argument('--reference-variant');p.add_argument('--reference-validation');p.add_argument('--output',required=True)
    a=p.parse_args()
    if bool(a.reference_variant)!=bool(a.reference_validation):p.error('Reference variant and gate are a pair')
    import fcntl
    lock=ROOT/'temp/matmul-benchmark.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        report=benchmark(a.task,a.variant,a.validation,a.output,a.reference_variant,a.reference_validation)
    print(json.dumps({'status':report['status'],'task_id':a.task,'variant':a.variant,'shapes':len(report['shapes'])}))


if __name__=='__main__':main()
