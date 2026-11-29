"""Resource admission and noise decisions for opt-in engineering workloads (not P7)."""
import math
import statistics


def resource_preflight(task, shape, *, free_bytes):
    if not shape or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError("workload dimensions must be positive integers")
    if task.startswith("matmul"):
        if len(shape) != 3: raise ValueError("GEMM axes are M,N,K")
        m,n,k=shape
        weight=2*k*n
        inputs=2*(m*k+k*n+(n if 'bias' in task else 0))
        output=2*m*n
        flops=2*m*n*k
        # Budget FP32 reference conversions, validation clones, library workspace and headroom.
        estimate=8*(inputs+output)+512*2**20
        logical=2*(m*k+k*n+m*n)
    else:
        if len(shape) not in (1,2): raise ValueError("expected vector or row geometry")
        elements=math.prod(shape); weight=0; flops=None
        inputs=2*(3*elements+2*shape[-1]);output=4*elements
        estimate=12*(inputs+output)+256*2**20
        logical=None
    return {"shape":shape,"axes":"M,N,K" if len(shape)==3 else "task-defined",
            "input_bytes":inputs,"output_bytes":output,"weight_bytes":weight,
            "estimated_peak_budget_bytes":estimate,"free_bytes":free_bytes,
            "admitted":estimate<=min(free_bytes//2,8*2**30),"flops":flops,
            "minimum_logical_bytes":logical,
            "arithmetic_intensity_flop_per_byte":flops/logical if flops else None,
            "estimate_kind":"conservative admission budget, not measured peak or DRAM traffic"}


def noise_gate(pairs):
    rows=[]
    for p in pairs:
        vals=[p[name]["samples_us"] for name in ("reference","candidate")]
        valid=all(len(v)>=3 and all(math.isfinite(x) and x>0 for x in v) for v in vals)
        if not valid:
            rows.append({"valid":False,"passed":False});continue
        med=[statistics.median(v) for v in vals]
        iqr=[(statistics.quantiles(v,n=4,method="inclusive")[2]-statistics.quantiles(v,n=4,method="inclusive")[0])/m for v,m in zip(vals,med)]
        drift=abs(med[0]/med[1]-1)
        rows.append({"valid":True,"drift":drift,"relative_iqr":iqr,"passed":drift<=.1 and max(iqr)<=.1})
    maximum=max([v.get("drift",1) for v in rows] or [1])
    return {"passed":len(rows)==2 and all(v["passed"] for v in rows),"controls":rows,
            "minimum_gain":max(.03,3*maximum),"max_relative_iqr":.1,"max_regression":.1}
