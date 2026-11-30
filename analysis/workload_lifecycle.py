"""Source-derived lifecycle views and an allowlisted, causal Agent context."""
import copy
import math
from analysis.lifetimes import Lifetime,summarize

MODES=("none","logical","layered")
CANDIDATE_FIELDS={"id","plan","source_sha256","source","hypothesis","falsification","build_entry"}
HISTORY_FIELDS={"candidate_id","status","latencies_us","correctness","cost","evidence_id","error"}


def lifetime_view(task,shape,plan,mode):
    if mode not in MODES:raise ValueError("unknown lifecycle input group")
    if mode=="none":return None
    if any(type(x) is not int or x<=0 for x in shape):raise ValueError("invalid workload shape")
    m,n=shape[:2];strategy=plan["strategy"];lives=[]
    def add(name,dims,dtype,storage,unit,start,end):
        lives.append(Lifetime(name,tuple(dims),dtype,storage,unit,start,end,"logical_stage","static_model"))
    if task=="residual_rmsnorm_v1":
        width=max(plan["threads"],1<<(n-1).bit_length())
        add("output",[m,n],"float16","output","invocation",0,4)
        if strategy=="writeback":
            add("rounded_U",[m,n],"float16","workspace","invocation",0,2)
            add("values",[width],"float32","fragment","block",1,3)
        elif strategy=="retain":add("rounded_U",[width],"float16","fragment","block",0,3)
        elif strategy!="recompute":raise ValueError("unregistered residual storage action")
        add("squared",[width],"float32","fragment","block",0,2)
        add("total",[1],"float32","fragment","block",2,3)
    elif task=="matmul_bias_silu_v1":
        if len(shape)!=3:raise ValueError("GEMM axes are M,N,K")
        k=shape[2]
        add("A_FP32",[m,k],"float32","conversion","invocation",1,2)
        add("B_FP32",[k,n],"float32","conversion","invocation",1,2)
        add("product_FP32",[m,n],"float32","workspace","invocation",2,3)
        if strategy=="split":
            add("C_FP16",[m,n],"float16","workspace","invocation",3,4)
            add("D_FP16",[m,n],"float16","workspace","invocation",4,5)
            add("D_FP32",[m,n],"float32","workspace","invocation",5,6)
            add("SiLU_FP32",[m,n],"float32","workspace","invocation",6,7)
            add("output",[m,n],"float16","output","invocation",7,8)
        elif strategy in ("early","late"):
            add("output",[m,n],"float16","output","invocation",0 if strategy=="early" else 3,4)
        else:raise ValueError("unregistered GEMM epilogue storage action")
    else:raise ValueError("unsupported source family")
    def peak(unit):
        rows=[r for r in lives if r.unit==unit]
        return max([sum(r.bytes for r in rows if r.produced<=s<=r.last_use) for s in {x.produced for x in rows}] or [0])
    result={"source":"declared logical lifetimes from frozen controlled source","invocation_peak_bytes":peak("invocation"),
            "block_logical_peak_bytes":peak("block"),"measured_occupancy":None,
            "limits":["not measured allocator reservation","unknown library workspace","not physical registers or DRAM bytes"]}
    if mode=="layered":result.update(summary=summarize(lives),allocation_order=[r.to_dict() for r in lives])
    return result


def decision_context(task,shape,candidates,history,parent,profile,mode):
    if mode not in MODES:raise ValueError("unknown lifecycle input group")
    if any(set(c)-CANDIDATE_FIELDS for c in candidates):raise ValueError("candidate metadata may not contain observations")
    ids={c["id"] for c in candidates}
    if len(ids)!=len(candidates):raise ValueError("duplicate candidate id")
    if any(set(h)-HISTORY_FIELDS or h.get("candidate_id") not in ids for h in history):raise ValueError("history exposes unknown or unallowlisted data")
    if len({h["candidate_id"] for h in history})!=len(history):raise ValueError("repeated candidate history")
    result={"task":task,"shape_axes":"M,N,K" if len(shape)==3 else "M,N","shape":list(shape),
            "candidates":copy.deepcopy(candidates),"history":copy.deepcopy(history),"parent":copy.deepcopy(parent),
            "common_parent_profile":copy.deepcopy(profile),"lifetime_info":None}
    if mode!="none":result["lifetime_info"]={c["id"]:lifetime_view(task,shape,c["plan"],mode) for c in candidates}
    return result
