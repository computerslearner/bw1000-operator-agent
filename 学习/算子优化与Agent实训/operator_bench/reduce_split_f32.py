"""OP02 single-row baseline versus split/merge candidates; development evidence only."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import statistics
import time
import torch

from .cuda import ROOT, load_cuda
from .basic_reduce_f32_check import SHAPES, ATOL, RTOL, _inputs, _special_inputs
from .advanced_f32_check import _check_fp32_case
from .advanced_f32_reference import configure_cuda_precision
from .benchmark_f32 import _paired_round, _input_hash

SPLITS = (1, 2, 4)
SOURCES = ['exercises/cuda_ops.cu', 'exercises/reduce_sum_split.cu',
           'operator_bench/reduce_split_f32.py', 'operator_bench/cuda.py',
           'operator_bench/basic_reduce_f32_check.py', 'operator_bench/advanced_f32_check.py',
           'operator_bench/advanced_f32_reference.py', 'operator_bench/benchmark_f32.py',
           'tests/test_reduce_split_f32.py']


def geometry(shape, splits):
    if type(splits) is not int or splits not in SPLITS or len(shape) != 2 or min(shape) <= 0:
        raise ValueError('positive matrix and splits=1/2/4 required')
    rows, cols = shape
    return dict(block=256, splits=splits, kernel_count=1 if splits==1 else 2,
                partial_blocks=rows*splits, merge_blocks=0 if splits==1 else rows,
                workspace_bytes=0 if splits==1 else rows*splits*4,
                chunk_columns=(cols+splits-1)//splits)


def load_split():
    if not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError('NVIDIA CUDA PyTorch required')
    from torch.utils.cpp_extension import load
    source=ROOT/'exercises/reduce_sum_split.cu'
    headers=ROOT/'temp/python-dev/usr/include'
    includes=[str(headers/'python3.10'),str(headers)] if headers.exists() else []
    return load(name='oplab_reduce_split_'+hashlib.sha256(source.read_bytes()).hexdigest()[:12],
                sources=[str(source)],extra_include_paths=includes,
                extra_cuda_cflags=['-O2','-lineinfo'],verbose=False)


def function(splits):
    geometry((1,1),splits)
    if splits==1:
        module=load_cuda()
        return lambda x: module.reduce_sum(x,256)
    module=load_split()
    return lambda x: module.reduce_sum_split(x,256,splits)


def reference(x):
    return torch.sum(x,dim=-1,keepdim=True,dtype=torch.float32)


def cases():
    for index,shape in enumerate(SHAPES,1):
        for seed in (2026,2027):yield f'R{index:02d}-random-{seed}',seed,_inputs(shape,seed,'cpu')
    for name,(x,) in zip(('R06-tail','R03-cancellation','R01-ones'),_special_inputs('cpu')):
        yield name,None,x


def check_case(fn,x,device,input_file=None):
    return _check_fp32_case(fn,reference,(x,),device,input_file,atol=ATOL,rtol=RTOL)


def input_case(case_id, original, inputs_dir):
    if inputs_dir is None:return original,None
    p=Path(inputs_dir)/(case_id+'.pt');p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        saved=torch.load(p,map_location='cpu',weights_only=True)
        if (not isinstance(saved,torch.Tensor) or saved.dtype!=torch.float32 or not saved.is_contiguous()
                or saved.shape!=original.shape or not torch.equal(saved.view(torch.uint8),original.view(torch.uint8))):
            raise ValueError('saved input differs: '+str(p))
    else:
        torch.save(original,p);saved=original
    return saved,p


@torch.inference_mode()
@torch.autocast(device_type='cuda',enabled=False)
def check(splits=1,inputs_dir=None):
    settings=configure_cuda_precision();fn=function(splits);records=[]
    for case_id,seed,x in cases():
        saved,path=input_case(case_id,x,inputs_dir)
        records.append(dict(check_case(fn,saved,'cuda',path),case_id=case_id,seed=seed))
    x=_inputs((3,33),2026,'cuda');first=fn(x);saved_first=first.clone()
    x[:,0].add_(.5);second=fn(x);torch.cuda.synchronize()
    torch.testing.assert_close(second,reference(x.clone()),atol=ATOL,rtol=RTOL)
    torch.testing.assert_close(first,saved_first,atol=0,rtol=0)
    return dict(status='provisional_pass',correct=True,task_id='OP02',spec_version='weekly-v2.0',
                numeric_profile='F32-v1',splits=splits,block=256,cases=len(records),case_results=records,
                same_input_address_check=True,output_lifetime_check=True,
                atol=ATOL,rtol=RTOL,tolerance_status='provisional',precision_settings=settings)


def source_hashes():
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in SOURCES}


@torch.inference_mode()
@torch.autocast(device_type='cuda',enabled=False)
def evaluate(shape_id=0,splits=1,inputs_dir=None):
    if type(shape_id) is not int or not 0<=shape_id<len(SHAPES):raise ValueError('shape-id must be 0..7')
    start=time.perf_counter();fn=function(splits);load_seconds=time.perf_counter()-start
    validation=check(splits,inputs_dir)
    cpu,path=input_case(f'R{shape_id+1:02d}-random-2026',_inputs(SHAPES[shape_id],2026,'cpu'),inputs_dir)
    x=cpu.cuda();before=x.clone();scheduler=random.Random(17)
    records=[dict(_paired_round(lambda:fn(x),lambda:reference(x),scheduler),round_id=i) for i in range(3)]
    torch.cuda.synchronize()
    assert torch.equal(x.view(torch.uint8),before.view(torch.uint8)),'timing changed an input'
    timing={}
    for name in ('candidate','reference'):
        event=[v for r in records for v in r[name]['event']['samples_us']]
        wall=[v for r in records for v in r[name]['wall']['group_mean_us']]
        timing[name]=dict(event_single_us=statistics.median(event),wall_group_mean_us=statistics.median(wall))
    return dict(status='provisional_pass',correct=True,task_id='OP02',spec_version='weekly-v2.0',
                numeric_profile='F32-v1',shape_id=f'R{shape_id+1:02d}',shape=list(cpu.shape),seed=2026,
                candidate_id=f'reduce-split-s{splits}-b256',**geometry(cpu.shape,splits),
                timing=timing,wall_speedup=timing['reference']['wall_group_mean_us']/timing['candidate']['wall_group_mean_us'],
                rounds=records,validation=validation,input_sha256=_input_hash((cpu,)),input_file=str(path) if path else None,
                compile_or_load_seconds=load_seconds,source_sha256=source_hashes(),
                timing_protocol_id='weekly-v2.0-op02-split-paired-diagnostic-v1',scheduling_seed=17,
                timing_scope='normal full call including output, partial workspace allocation and both kernels when split',
                tolerance_status='provisional',atol=ATOL,rtol=RTOL,torch=torch.__version__,cuda=torch.version.cuda,
                device=str(torch.cuda.get_device_properties(0)),recorded_at=datetime.now(timezone.utc).isoformat())


def write_csv(path,report):
    fields=['task_id','numeric_profile','shape_id','candidate_id','implementation','round_id',
            'metric','sample_id','inner_repeats','elapsed_us','group_total_us','timing_protocol_id','tolerance_version']
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in report['rounds']:
            for name in ('candidate','reference'):
                for metric,key,repeats in [('event','samples_us',1),('wall','group_mean_us',50)]:
                    for i,value in enumerate(r[name][metric][key]):
                        row={k:report[k] for k in ('task_id','numeric_profile','shape_id','candidate_id','timing_protocol_id')}
                        w.writerow(dict(row,implementation=name,round_id=r['round_id'],metric=metric,sample_id=i,
                                        inner_repeats=repeats,elapsed_us=value,
                                        group_total_us=r[name][metric]['group_total_us'][i] if metric=='wall' else '',
                                        tolerance_version=f'OP02-F32-v1-provisional-atol{ATOL}-rtol{RTOL}'))


@torch.inference_mode()
def profile(shape_id,splits,inputs_dir):
    settings=configure_cuda_precision();fn=function(splits)
    cpu,path=input_case(f'R{shape_id+1:02d}-random-2026',_inputs(SHAPES[shape_id],2026,'cpu'),inputs_dir)
    validation=check_case(fn,cpu,'cuda',path);x=cpu.cuda()
    for _ in range(20):fn(x)
    torch.cuda.synchronize()
    with torch.cuda.profiler.profile():fn(x);torch.cuda.synchronize()
    return dict(task_id='OP02',numeric_profile='F32-v1',shape_id=f'R{shape_id+1:02d}',
                shape=list(cpu.shape),**geometry(cpu.shape,splits),input_sha256=_input_hash((cpu,)),
                input_file=str(path),validation=validation,source_sha256=source_hashes(),precision_settings=settings,
                note='Profile capture only; excluded from normal timing')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['check','benchmark','profile'],default='check')
    p.add_argument('--splits',type=int,choices=SPLITS,default=1)
    p.add_argument('--shape-id',type=int,choices=range(8),default=0)
    p.add_argument('--inputs-dir',default=str(ROOT/'results/learning/11_v2_f32/reduce-split-inputs'))
    p.add_argument('--output');a=p.parse_args();out=Path(a.output) if a.output else None
    if a.mode!='check' and not out:p.error('benchmark/profile requires a new --output')
    if out and (out.exists() or (a.mode=='benchmark' and out.with_suffix('.csv').exists())):
        p.error('output exists; use a new observation path')
    try:
        r=(check(a.splits,a.inputs_dir) if a.mode=='check' else
           evaluate(a.shape_id,a.splits,a.inputs_dir) if a.mode=='benchmark' else
           profile(a.shape_id,a.splits,a.inputs_dir));code=0
    except Exception as error:r=dict(status='error',correct=False,error=str(error));code=1
    if out:
        out.parent.mkdir(parents=True,exist_ok=True)
        if code==0 and a.mode=='benchmark':write_csv(out.with_suffix('.csv'),r)
        with out.open('x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:r[k] for k in ('status','splits','cases','timing','error') if k in r},ensure_ascii=False))
    raise SystemExit(code)


if __name__=='__main__':main()
