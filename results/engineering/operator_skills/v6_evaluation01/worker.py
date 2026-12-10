"""Trusted scorer. All candidate execution uses the public prepared source API."""
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time

import torch

from experiment import ROOT, OUT, PRIVATE, read, save, sha
from optimization.prepared_source import prepare
from runner.task_registry import get_task_adapter
from runner.timing import benchmark_weekly_pair
from runner.weekly import check_call, check_lifecycle, tensor_hash


def geometric(values):
    if not values or any(v is None or not math.isfinite(v) or v<=0 for v in values):return None
    return math.exp(sum(map(math.log,values))/len(values))


def pair(left,right):
    raw=benchmark_weekly_pair(left,right)
    iqrs=[]
    for arm in ('reference','candidate'):
        values=raw[arm]['wall_group_mean_us']['samples_us']
        q=statistics.quantiles(values,n=4,method='inclusive')
        iqrs.append((q[2]-q[0])/statistics.median(values))
    return {'raw':raw,'ratio':raw['wall_speedup'],'stable':max(iqrs)<=.1,
            'max_relative_iqr':max(iqrs),
            'candidate_us':raw['candidate']['wall_group_mean_us']['median_us'],
            'reference_us':raw['reference']['wall_group_mean_us']['median_us']}


def calibrate(call):
    controls=[pair(call,call) for _ in range(2)]
    d=max(max(p['ratio'],1/p['ratio'])-1 for p in controls)
    return {'controls':controls,'d':d,'gain':max(.03,3*d),
            'stable':d<=.1 and all(p['stable'] for p in controls)}


def native(task):
    from optimization.native_baselines import NATIVE
    from optimization.library_baselines import library_call
    if task.key in NATIVE:return NATIVE[task.key]
    if task.key=='residual_rmsnorm_v1':return 'equivalent staged PyTorch with rounded U',task.reference.reference
    return 'FP32 GEMM with explicit C/D FP16 rounding and FP32 SiLU',lambda *args:library_call(task.key,args)


def inputs(task,shape,seed,pattern='uniform'):
    row=dict(zip(task.dimensions,shape),pattern=pattern,seed=seed)
    return tuple(v.to('cuda') for v in task.reference.make_inputs(row))


def call_for(task,cid,package,values):
    return prepare(task.key,cid,package['path'],*values)


def checked(task,cid,package,shape,seed):
    tol={'atol':task.atol,'rtol':task.rtol};rows=[]
    def fn(*v):return call_for(task,cid,package,v)()
    for pattern,s in [('uniform',seed),('uniform',seed+1),('zeros',0),('tail_probe',0)]:
        values=inputs(task,shape,s,pattern)
        rows.append({'pattern':pattern,'seed':s,**check_call(task,fn,values,**tol)})
    values=inputs(task,shape,seed)
    rows.append({'lifecycle':True,**check_lifecycle(task,fn,values,**tol)})
    return all(r['status']=='provisional_pass' for r in rows),rows


def choose(items,history,method,seed,liveness=True):
    visited={h['index'] for h in history};remaining=[i for i in items if i['index'] not in visited]
    if not remaining:return None
    if method=='grid':return remaining[0]
    rng=random.Random(seed+len(history))
    if method=='random':return rng.choice(remaining)
    vector=lambda i:i['vector'] if liveness else i['vector'][:3]
    prior=lambda i:sum(vector(i))
    passed=[h for h in history if h.get('wall_geomean_us') is not None]
    if method=='structural':
        tried={i['plan']['strategy'] for i in items if i['index'] in visited}
        untried=[i for i in remaining if i['plan']['strategy'] not in tried]
        if untried:return min(untried,key=prior)
        means={s:geometric([h['wall_geomean_us'] for h in passed if items[h['index']]['plan']['strategy']==s])
               for s in {i['plan']['strategy'] for i in remaining}}
        return min(remaining,key=lambda i:(means[i['plan']['strategy']] or float('inf'),prior(i)))
    if method=='calibrated' and len(passed)>=3:
        import numpy as np
        x=np.array([[1.,*vector(items[h['index']])] for h in passed]);y=np.log([h['wall_geomean_us'] for h in passed])
        coefficients=np.linalg.solve(x.T@x+np.eye(x.shape[1])*.1,x.T@y)
        return min(remaining,key=lambda i:float(np.dot([1.,*vector(i)],coefficients)))
    return min(remaining,key=prior)


def smoke(req,spec):
    task=get_task_adapter(req['task']).task;values=inputs(task,req['shape'],80301)
    started=time.perf_counter();fn=call_for(task,req['candidate'],req['package'],values)
    fn();torch.cuda.synchronize();cold=time.perf_counter()-started
    passed,checks=checked(task,req['candidate'],req['package'],req['shape'],80301+req['repeat']*11)
    gates=calibrate(fn);label,reference=native(task)
    timing=pair(lambda:reference(*values),fn) if passed else None
    negatives={}
    wrong={'missing_tail':lambda x,g:torch.cat([task.reference.reference(x,g)[:,:-1],torch.zeros_like(x[:,-1:])],-1),
           'wrong_axis':lambda x,g:(x.float()*torch.rsqrt(x.float().square().mean(0,keepdim=True)+1e-5)*g.float()).half(),
           'wrong_dtype':lambda x,g:task.reference.reference(x,g).float(),
           'mutates_input':lambda x,g:task.reference.reference(x.add_(1),g)}
    for name,bad in wrong.items():
        check=check_call(task,bad,inputs(task,req['shape'],80301),atol=task.atol,rtol=task.rtol)
        negatives[name]={'rejected':check['status']!='provisional_pass','check':check}
    return {'correct':passed,'checks':checks,'negative_controls':negatives,'reference':label,
            'cold_load_and_first_call_seconds':cold,'cold_build':req['package'],
            'calibration':gates,'timing':timing,'public_entry':'optimization.prepared_source.prepare'}


def search(req,spec):
    task=get_task_adapter(req['task']).task;items=spec['pools'][task.key]
    packages=read(OUT/'pool-packages.json')[task.key]
    eligible=items
    if req['ablation']=='fixed_fusion':
        initial=items[0]['plan']['strategy']
        eligible=[i for i in items if i['plan']['strategy']==initial]
    history=[];cals={};values={};initial_calls={}
    initial=items[0]
    for shape in spec['development_shapes'][task.key]:
        key='x'.join(map(str,shape));values[key]=inputs(task,shape,req['seed'])
        initial_calls[key]=call_for(task,initial['candidate'],packages[str(initial['index'])],values[key])
        cals[key]=calibrate(initial_calls[key])
    method='static' if req['ablation']=='without_calibration' else req['method']
    times={'validation':0.,'timing':0.,'setup':0.};started=time.perf_counter()
    for step in range(min(req['maximum'],len(eligible))):
        item=choose(eligible,history,method,req['seed'],req['ablation']!='without_lifecycle')
        ref=packages[str(item['index'])];row={'index':item['index'],'candidate':item['candidate'],
             'plan':item['plan'],'attempt':step+1,'package':ref,'status':'started'}
        begin=time.perf_counter()
        if ref['status']!='compiled':row.update(status='compile_failed',error=ref.get('error'))
        else:
            checks=[];valid=True
            for shape in spec['development_shapes'][task.key]:
                ok,rows=checked(task,item['candidate'],ref,shape,req['seed']);checks.append({'shape':shape,'checks':rows});valid=valid and ok
            row['checks']=checks;row['correct']=valid
            times['validation']+=time.perf_counter()-begin
            if valid:
                scores=[];measurements=[];t0=time.perf_counter()
                for key,v in values.items():
                    call=call_for(task,item['candidate'],ref,v)
                    measured=pair(initial_calls[key],call)
                    measurements.append({'shape':key,**measured});scores.append(measured['candidate_us'])
                times['timing']+=time.perf_counter()-t0
                row.update(measurements=measurements,status='measured',
                    qualified=all(m['stable'] and cals[m['shape']]['stable'] for m in measurements))
                if row['qualified']:row['wall_geomean_us']=geometric(scores)
            else:row['status']='correctness_failed'
        row['seconds']=time.perf_counter()-begin;history.append(row)
        save(Path('/published')/('attempt-'+str(step+1)+'.json'),row)
        save(Path('/published')/'progress.json',{'completed':step+1,'maximum':req['maximum'],'space_size':len(eligible)})
    checkpoints={}
    for budget in (16,32,64):
        if budget>req['maximum']:continue
        prefix=history[:budget];passed=[r for r in prefix if r.get('wall_geomean_us')]
        best=min(passed,key=lambda r:r['wall_geomean_us']) if passed else None
        checkpoints[str(budget)]={'attempts':len(prefix),'space_exhausted':len(prefix)<budget,
             'failures':sum(r['status'] in ('compile_failed','correctness_failed') for r in prefix),
             'unqualified':sum(r['status']=='measured' and not r['qualified'] for r in prefix),
             'best':None if best is None else {k:best[k] for k in ('index','candidate','plan','wall_geomean_us')}}
    return {'task':task.key,'request':req,'calibration':cals,'attempts':len(history),'checkpoints':checkpoints,
            'wall_seconds':time.perf_counter()-started,'cost_components':times,
            'space_size':len(eligible),'full_space_size':len(items),'model_calls':0,
            'space_ablation':req['ablation']=='fixed_fusion',
            'selection_rule':'best correct and stable full-shape complete-call geometric mean; no partial collection'}


def main():
    req=read(sys.argv[1]);spec=read(OUT/'protocol.json')
    if sha(OUT/'protocol.json')!=req['protocol_sha256']:raise ValueError('protocol changed')
    os.sched_setaffinity(0,{spec['cpu']});torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    from runner.device import verify_assigned_device
    device=verify_assigned_device()
    if device['pci_bus_id']!=spec['pci']:raise ValueError('physical device changed')
    started=time.time()
    with torch.inference_mode():result={'smoke':smoke,'search':search}[req['operation']](req,spec)
    result.update(status='completed',device=device,started=started,finished=time.time(),
                  pid=os.getpid(),worker_sha256=sha(__file__))
    save('/published/result.json',result)


if __name__=='__main__':main()
