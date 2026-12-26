"""Fixed, already-validated device packages: host call-path diagnosis, no model."""
import argparse
import json
import os
import hashlib
import base64
import subprocess
import sys
from pathlib import Path

import torch
from optimization.jobs import device_slot
from runner.contract import ROOT,report_run_id
from runner.device import verify_assigned_device
from runner.device_package import LaunchGraph,prepare_launch,prepared_launch_binding
from runner.device_pool import scan
from runner.process import save
from runner.task_registry import get_task_adapter
from runner.timing import benchmark_weekly_pair
from runner.weekly import make_timed_calls,check_regular_call,check_lifecycle,tensor_hash


def read(path):return json.loads(Path(path).read_bytes())


@torch.inference_mode()
def main():
    cli=argparse.ArgumentParser();cli.add_argument('task',choices=('reduce_sum_v1','softmax_v1'));cli.add_argument('window',type=int)
    args=cli.parse_args();batch=ROOT/'learning/harness-improvement'
    work=batch/'diagnostics'/args.task/f'window-{args.window}';work.mkdir(parents=True,exist_ok=False)
    task=get_task_adapter(args.task).task
    old=ROOT/'learning/three-scales/optimization'/args.task
    decision=read(old/'decision.json');records=read(old/'candidates.json')
    device_rows=read(ROOT/'env/device_mapping.json')['devices']
    selected=read(batch/'device-selection.json')['selected']
    result={'task':args.task,'window':args.window,'status':'running','mode':'trusted fixed packages in host process',
            'formal_performance_eligible':False,'not_comparable_to_prior_container_absolute_times':True,
            'prepared_binding':prepared_launch_binding(),'method_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'records':[],'kernel_pairs':{}}
    save(work/'report.json',result)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with device_slot(wait_seconds=120):
        result['device']=verify_assigned_device();result['device_before']=scan(device_rows)
        live=next(r for r in result['device_before'] if r['pci_bus_id']==selected['pci_bus_id'])
        if any(x['gpu_busy_percent'] is None or x['gpu_busy_percent']>10 for x in live['samples']):
            raise RuntimeError('Selected card not idle after acquiring stage lock; preserve this observation')
        calls_by_shape={}
        for label,cid in [('G0',decision['original']),('adopted',decision['adopted'])]:
            package=read(records[cid]['package'])
            for sid,m,n in [('D07',7,1003),('D03',128,1024),('D04',512,4096)]:
                row={'shape_id':sid,'M':m,'N':n,'pattern':'uniform','seed':20261212+args.window}
                inputs=tuple(x.to('cuda') for x in task.reference.make_inputs(row))
                entry=package['cases'][f'{m}x{n}'];graph=LaunchGraph(entry['graph'],entry['io']);prepared=prepare_launch(graph)
                assert prepared is not graph,'Prepared launcher unavailable for this device graph'
                shape=task.output_shape(inputs);dtype=getattr(torch,task.output_dtype)
                reference,full=make_timed_calls(task,{task.shape_key(row):graph},row,inputs)
                _,fast=make_timed_calls(task,{task.shape_key(row):prepared},row,inputs)
                calls_by_shape.setdefault(sid,{})[label]={'ctypes':full,'prepared':fast,'reference':reference}
                output=torch.empty(shape,dtype=dtype,device=inputs[0].device)
                def allocate():return torch.empty(shape,dtype=dtype,device=inputs[0].device)
                def preallocated():graph(*inputs,output);return output
                def prepared_preallocated():prepared(*inputs,output);return output
                def normal_call(*xs):
                    y=torch.empty(task.output_shape(xs),dtype=dtype,device=xs[0].device);graph(*xs,y);return y
                def prepared_call(*xs):
                    y=torch.empty(task.output_shape(xs),dtype=dtype,device=xs[0].device);prepared(*xs,y);return y
                checks={}
                for name,fn in [('ctypes',normal_call),('prepared',prepared_call)]:
                    checks[name]={'regular':check_regular_call(task,fn,inputs,atol=task.atol,rtol=task.rtol),
                                  'lifecycle':check_lifecycle(task,fn,inputs,atol=task.atol,rtol=task.rtol)}
                    assert all(v['status']=='provisional_pass' for v in checks[name].values()),checks[name]
                modes={'normal_ctypes':full,'allocation_only':allocate,'preallocated_ctypes':preallocated,
                       'normal_prepared':fast,'preallocated_prepared':prepared_preallocated}
                controls={name:benchmark_weekly_pair(fn,fn) for name,fn in modes.items()}
                pairs={name:benchmark_weekly_pair(full,fn) for name,fn in modes.items() if name!='normal_ctypes'}
                torch.cuda.synchronize()
                result['records'].append({'label':label,'candidate_id':cid,'shape_id':sid,'shape':[m,n],
                    'input_sha256':tensor_hash(*inputs),'checks':checks,'controls':controls,'paired_vs_normal_ctypes':pairs,
                    'boundary':'allocation_only and preallocated modes are diagnostic, not full-invocation performance claims'})
                save(work/'report.json',result)
        for sid,calls in calls_by_shape.items():
            g0,best=calls['G0'],calls['adopted']
            result['kernel_pairs'][sid]={
                'G0_vs_adopted_ctypes':benchmark_weekly_pair(g0['ctypes'],best['ctypes']),
                'G0_vs_adopted_prepared':benchmark_weekly_pair(g0['prepared'],best['prepared']),
                'torch_vs_G0_prepared':benchmark_weekly_pair(g0['reference'],g0['prepared']),
                'torch_vs_adopted_prepared':benchmark_weekly_pair(best['reference'],best['prepared'])}
            save(work/'report.json',result)
        result['device_after']=scan(device_rows);result['status']='completed';save(work/'report.json',result)
    print(json.dumps({'task':args.task,'window':args.window,'status':'completed','records':len(result['records'])}))


def softmax_regression():
    """Inspect the two frozen binaries and recapture comparable device profiles."""
    from optimization.device_worker import score
    from runner.profile import analyze_profile
    work=ROOT/'learning/harness-improvement/diagnostics/softmax-regression'
    work.mkdir(parents=True,exist_ok=False)
    records=read(ROOT/'learning/three-scales/optimization/softmax_v1/candidates.json')
    candidates={'C3':'a2c11eaff216af5e2855e7717a13ea5424b16643ddcaf2fbcb06644fc76be3e1',
                'C4':'82008288299e9d2d89e4fe4c133c6dd2a8b43f9d4dea4c04b956a1d902716f06'}
    result={'status':'running','task':'softmax_v1','shape_id':'D04','shape':[512,4096],
            'method_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'records':{},'note':'Binary resource metadata and kernel timing are diagnostics; occupancy is not measured.'}
    for label,cid in candidates.items():
        record=records[cid];package=read(record['package']);graph=package['cases']['512x4096']['graph']
        folder=work/label;folder.mkdir()
        row={'candidate_id':cid,'calls':graph['calls'],'binaries':[],'profiles':[]}
        result['records'][label]=row
        for index,encoded in enumerate(graph['binaries']):
            blob=base64.b64decode(encoded,validate=True);path=folder/f'binary-{index}.hsaco';path.write_bytes(blob)
            completed=subprocess.run(['/opt/dtk/llvm/bin/llvm-readobj','--notes',str(path)],capture_output=True,text=True)
            notes=folder/f'binary-{index}-notes.txt';notes.write_text(completed.stdout+completed.stderr)
            row['binaries'].append({'sha256':hashlib.sha256(blob).hexdigest(),'path':str(path),
                                    'notes':str(notes),'returncode':completed.returncode})
        for index in range(1,4):
            args=['--baseline-report',record['report'],'--shape-id','D04','--implementation','candidate','--repeats','20']
            with device_slot(wait_seconds=120) as slot:
                path,data=score(folder/f'profile-{index}','runner.profile',args,report_run_id(),
                                [Path(record['package'])],read(record['report']),180,slot)
            if data.get('status')!='captured':raise RuntimeError('Profile failed: '+str(path))
            analysis=analyze_profile(Path(path).parent)
            row['profiles'].append({k:analysis.get(k) for k in ('status','kernel_timing','observed_launch_sequence',
                'launch_configurations','hardware_counters','device_pci_bus_id')})
            save(work/'report.json',result)
    result['status']='completed';save(work/'report.json',result)
    print(json.dumps({'status':result['status'],'candidates':list(candidates)}))


if __name__=='__main__':
    if '--softmax-regression' in sys.argv:softmax_regression()
    else:main()
