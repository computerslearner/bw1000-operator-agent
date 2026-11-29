"""Trusted-source workload builds, exact shape witnesses and full-call measurements."""
import contextlib
import json
import math
import os
from pathlib import Path
import statistics
import time

import torch

from runner.observation import digest
from runner.process import save
from runner.timing import benchmark_pair, weekly_summary


def normal_pair(reference,candidate):
    pilots=[]
    for fn in (reference,candidate):
        torch.cuda.synchronize();start=time.perf_counter();fn();torch.cuda.synchronize()
        pilots.append((time.perf_counter()-start)*1e6)
    repeats=max(3,min(50,math.ceil(10000/max(pilots))))
    value=benchmark_pair(reference,candidate,synchronize=torch.cuda.synchronize,
        config={"warmup":10,"iterations_per_group":repeats,"groups":9,"max_relative_iqr":.1})
    value["protocol"]="bw1000-workloads-v1-full-call"
    value["pilot_us"]=pilots
    value["event_diagnostic"]={}
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    for name,fn in (("reference",reference),("candidate",candidate)):
        events=[];singles=[]
        for _ in range(15):
            torch.cuda.synchronize();start=time.perf_counter_ns()
            a.record();fn();b.record();b.synchronize()
            singles.append((time.perf_counter_ns()-start)/1000)
            events.append(a.elapsed_time(b)*1000)
        value["event_diagnostic"][name]={"event":weekly_summary(events),"synchronized_single_wall":weekly_summary(singles)}
    return value


def allocation(call):
    torch.cuda.synchronize();before=torch.cuda.memory_allocated();reserved=torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats();out=call();torch.cuda.synchronize()
    return {"allocated_before_bytes":before,"reserved_before_bytes":reserved,
            "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
            "incremental_peak_bytes":torch.cuda.max_memory_allocated()-before,
            "peak_reserved_bytes":torch.cuda.max_memory_reserved(),"output_bytes":out.numel()*out.element_size()}


def build_trusted(source,shape,plan,directory):
    import tilelang
    import tvm_ffi
    from runner.compiler import load_candidate
    from optimization.device_export import device_image
    directory.mkdir(parents=True,exist_ok=True)
    compile_original=tilelang.compile
    callback=tvm_ffi.get_global_func("tilelang_callback_hcu_compile")
    objects=[];records=[]
    def binary(*args):
        data=callback(*args);objects.append(bytes(data));return data
    def compiled(*args,**kwargs):
        start=time.perf_counter();before=len(objects);kernel=compile_original(*args,**kwargs)
        index=len(records);stem=directory/f"stage{index}"
        stem.with_suffix(".hip").write_text(kernel.get_kernel_source())
        stem.with_suffix(".tir").write_text(str(kernel.prim_func))
        launches=[]
        for symbol,func in kernel.adapter.device_mod.functions.items():
            sizes={str(k):int(v) for k,v in func.attrs["thread_extent"].items()}
            launches.append({"symbol":symbol.name_hint,"grid":[sizes.get("blockIdx."+a,1) for a in "xyz"],
                "block":[sizes.get("threadIdx."+a,1) for a in "xyz"],
                "dynamic_shared_bytes":int(func.attrs.get("dyn_shared_memory_buf",0)),
                "evidence":"compiled launch metadata; actual launch cross-checked separately with hipprof"})
        if len(objects)!=before+1:raise ValueError("expected one newly compiled object; cache must be disabled")
        stem.with_suffix(".hsaco").write_bytes(device_image(objects[-1]))
        records.append({"seconds":time.perf_counter()-start,"launches":launches,
                        "artifacts":{str(p.name):digest(p) for p in (stem.with_suffix(s) for s in (".hip",".tir",".hsaco"))}})
        return kernel
    tilelang.compile=compiled
    tvm_ffi.register_global_func("tilelang_callback_hcu_compile",binary,override=True)
    try:
        module=load_candidate(source)
        strategy=plan.get("strategy")
        if strategy is not None:module.STRATEGY=strategy
        fn=module.build(*shape,**{k:v for k,v in plan.items() if k!="strategy"})
    finally:
        tilelang.compile=compile_original
        tvm_ffi.register_global_func("tilelang_callback_hcu_compile",callback,override=True)
    (directory/"source.py").write_bytes(source.read_bytes())
    save(directory/"build.json",{"source":str(source),"source_sha256":digest(source),"shape":shape,"plan":plan,"stages":records,"cache":"disabled"})
    return fn,records


def candidate_call(task,kernel,values,poison=False):
    shape=task.output_shape(values)
    def fn(*args):
        inputs=args or values
        output=torch.full(shape,float("nan"),device="cuda",dtype=getattr(torch,task.output_dtype)) if poison else torch.empty(shape,device="cuda",dtype=getattr(torch,task.output_dtype))
        kernel(*inputs,output)
        return output
    return fn


def residual_witness(shape,functions,reference):
    m,n=shape
    x=torch.zeros((m,n),device="cuda",dtype=torch.float16);r=torch.zeros_like(x)
    g=torch.ones(n,device="cuda",dtype=torch.float16)
    x[0,0]=.001556396484375;r[0,0]=.0024890899658203125
    expected=reference(x,r,g)
    u=x.float()+r.float()
    wrong=(u*torch.rsqrt(u.square().mean(-1,keepdim=True)+1e-5)*g.float()).half()
    left,right=expected[0,0].item(),wrong[0,0].item()
    if left==right:raise ValueError("shape witness does not distinguish intermediate rounding")
    if n==3584 and (left,right)!=(1.2783203125,1.279296875):raise ValueError("device reference disagrees with registered scalar witness")
    rows={}
    for name,fn in functions.items():
        try:
            out=fn(x,r,g);torch.cuda.synchronize();v=out[0,0].item()
            rows[name]={"observed":v,"exact_pass":v==left,"equals_omitted_rounding":v==right}
        except Exception as exc:rows[name]={"exact_pass":False,"error":str(exc)}
    return {"shape":shape,"x":x[0,0].item(),"residual":r[0,0].item(),"gamma":1,
            "device_contract":left,"device_omit_U_rounding":right,"distinguishes":left!=right,"implementations":rows}


def gemm_witness(shape,functions,reference):
    from optimization.rounding_audit import WITNESSES
    m,n,k=shape;rows={}
    for name,(left,right,bias,expected,counterexample) in WITNESSES.items():
        a=torch.zeros((m,k),device="cuda",dtype=torch.float16);b=torch.zeros((k,n),device="cuda",dtype=torch.float16)
        c=torch.zeros(n,device="cuda",dtype=torch.float16);a[0,0]=left;b[0,0]=right;c[0]=bias
        contract=reference(a,b,c)[0,0].item()
        dot=a[0,0].float()*b[0,0].float();pre=dot.half().float()+c[0].float()
        bad=torch.nn.functional.silu((dot+c[0].float()).half().float() if name=="product" else pre).half().item()
        if (contract,bad)!=(expected,counterexample):raise ValueError("GEMM device reference does not distinguish boundary")
        observed={}
        for label,fn in functions.items():
            try:
                out=fn(a,b,c);torch.cuda.synchronize();v=out[0,0].item()
                observed[label]={"observed":v,"exact_pass":v==contract}
            except Exception as exc:observed[label]={"exact_pass":False,"error":str(exc)}
        rows[name]={"device_contract":contract,"device_omit_boundary":bad,"implementations":observed}
    return rows
