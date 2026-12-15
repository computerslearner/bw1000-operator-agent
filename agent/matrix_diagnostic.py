"""Trusted gfx936 microprobes. No candidate import, release writes or promotion."""
import argparse
import os
import re
import statistics
import subprocess
from pathlib import Path

from agent.source_scoring import receipt
from runner.device import verify_assigned_device
from runner.process import save


def roots(log):
    errors = [line for line in log.splitlines() if "error:" in line]
    names = sorted(set(re.findall(r"__builtin_hcu_\w+", "\n".join(errors))))
    return dict(first=errors[0] if errors else None, builtins=names,
                constexpr=any("constexpr" in line for line in errors),
                matrix_load=any("matrix_load_" in name for name in names),
                ds_read=any("ds_read_" in name for name in names))


def probe(shape, mode, geometry):
    import tilelang.language as T
    m,n,k,bm,bn,bk,nt = shape
    full = geometry == "full"
    extra = geometry in ("full", "peel")
    stage = 2 if mode == "pipeline" else 0
    fp32 = mode.startswith("float")
    typ = "float32" if fp32 else "float16"
    macro = ("#define __builtin_hcu_mmac_16x16x8_f32 __builtin_amdgcn_mmac_f32_16x16x8f32\n"
             if fp32 else "#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16\n")
    gx = (n+bn-1)//bn if full else n//bn
    gy = (m+bm-1)//bm if full else m//bm

    @T.prim_func
    def mapped(A:T.Tensor((m,k),"float16"), B:T.Tensor((k,n),"float16"),
               Y:T.Tensor((m,n),"float16")):
        with T.Kernel(gx, gy, threads=nt) as (bx, by):
            T.import_source(macro)
            acc = T.alloc_fragment((bm,bn),"float32")
            T.clear(acc)
            for ko in T.Pipelined(k//bk, num_stages=stage):
                a = T.alloc_fragment((bm,bk),typ)
                b = T.alloc_fragment((bk,bn),typ)
                if mode == "direct" or mode == "float-direct":
                    T.copy(A[by*bm:(by+1)*bm,ko*bk:(ko+1)*bk],a)
                    T.copy(B[ko*bk:(ko+1)*bk,bx*bn:(bx+1)*bn],b)
                    T.gemm(a,b,acc)
                else:
                    sa = T.alloc_shared((bm,bk),"float16")
                    sb = T.alloc_shared((bk,bn),"float16")
                    T.copy(A[by*bm:(by+1)*bm,ko*bk:(ko+1)*bk],sa)
                    T.copy(B[ko*bk:(ko+1)*bk,bx*bn:(bx+1)*bn],sb)
                    if mode == "shared":
                        T.gemm(sa,sb,acc)
                    else:
                        if mode == "manual" or fp32:
                            for i,j in T.Parallel(bm,bk):
                                a[i,j] = T.Cast(typ,sa[i,j])
                            for i,j in T.Parallel(bk,bn):
                                b[i,j] = T.Cast(typ,sb[i,j])
                        else:
                            T.copy(sa,a)
                            T.copy(sb,b)
                        T.gemm(a,b,acc)
            for u,v in T.Parallel(bm,bn):
                if by*bm+u < m and bx*bn+v < n:
                    if extra:
                        Y[by*bm+u,bx*bn+v] = T.Cast("float16",acc[u,v]+T.Cast("float32",A[by*bm+u,k-1])*T.Cast("float32",B[k-1,bx*bn+v]))
                    else:
                        Y[by*bm+u,bx*bn+v] = T.Cast("float16",acc[u,v])
    return mapped


def compile_case(work, func, inc):
    import tilelang
    target = {"kind":"hcu","mcpu":"gfx936"}
    from tilelang import tvm
    with tvm.target.Target(target) as active:
        src = tilelang.lower(func, target=active).kernel_source
    hip = work/"kernel.cc"
    hip.write_text(src)
    obj = work/"kernel.hsaco"
    cmd = ["hipcc","-O3","-c","--offload-arch=gfx936","--genco","-std=c++17",
           "-I"+str(inc),"-o",str(obj),str(hip)]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    (work/"hipcc.log").write_text(result.stdout)
    row = dict(command=cmd, hip=receipt(hip), log=receipt(work/"hipcc.log"),
               errors=roots(result.stdout), compiled=result.returncode == 0)
    if row["compiled"]:
        asm = ["hipcc","-O3","--offload-arch=gfx936","--cuda-device-only","-S",
               "-std=c++17","-I"+str(inc),"-o","-",str(hip)]
        isa = subprocess.check_output(asm, text=True, stderr=subprocess.PIPE, timeout=120)
        row["assembly_command"] = asm
        (work/"isa.txt").write_text(isa)
        row.update(binary=receipt(obj), mmac=sorted(set(re.findall(r"v_mmac_\w+",isa))))
    return row


def time_regions(cases, out):
    import torch
    import tilelang
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    a = torch.randint(-2,3,(257,513),device="cuda",dtype=torch.float16)
    b = torch.randint(-2,3,(513,1025),device="cuda",dtype=torch.float16)
    calls = {}
    for name,fn in cases.items():
        f = tilelang.compile(fn, target={"kind":"hcu","mcpu":"gfx936"})
        m,n,k = (257,1025,513) if name=="full" else (256,1024,513 if name=="peel" else 512)
        x,y = (a[:m,:k].contiguous(),b[:k,:n].contiguous()) if name=="aligned" else (a,b)
        z = torch.full((x.shape[0], y.shape[1]), float("nan"),device="cuda",dtype=x.dtype)
        f(x,y,z)
        torch.testing.assert_close(z[:m,:n], (a[:m,:k].float() @ b[:k,:n].float()).half(), rtol=0, atol=0)
        if name in ("stride","peel") and not (z[m:].isnan().all() and z[:,n:].isnan().all()):
            raise ValueError("probe touched excluded output")
        calls[name] = lambda f=f,x=x,y=y,z=z:f(x,y,z)
    calls["torch"] = lambda:torch.mm(a,b)
    samples = {key:[] for key in calls}
    for f in calls.values():
        for _ in range(20):
            f()
    for i in range(9):
        keys = list(calls)
        for key in keys[i%len(keys):]+keys[:i%len(keys)]:
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(100):
                calls[key]()
            end.record()
            end.synchronize()
            samples[key].append(start.elapsed_time(end)*10)
    data = dict(event_us=samples, median_us={k:statistics.median(v) for k,v in samples.items()},
                formal_performance_eligible=False, scope="diagnostic only; preallocated probe outputs")
    save(out/"regions.json", data)
    print(data["median_us"],flush=True)


def run(out):
    import tilelang
    out.mkdir(parents=True,exist_ok=False)
    inc = Path(tilelang.__file__).resolve().parents[1]/"src"
    headers = [receipt(inc/"tl_templates/hcu"/name) for name in
               ("core/numeric/pk_fp4.hpp","mls/tl_mls_atom_gfx938.hpp")]
    shapes = {"M04":(257,1025,513,32,64,16,128),"L01":(512,512,512,64,64,32,256),
              "L04":(4096,512,4096,128,128,16,256)}
    save(out/"plan.json",dict(device=verify_assigned_device(),code=receipt(Path(__file__)),
         shapes=shapes,headers=headers,tilelang=tilelang.__version__,compiler=subprocess.check_output(
         ["hipcc","--version"],text=True),host=True,scoring_image=os.getenv("HLK_SCORING_IMAGE"),
         formal_performance_eligible=False))
    rows = {}
    cases = {}
    for key,shape in shapes.items():
        modes = ["float-direct","float-manual"] if key=="L04" else ["direct","shared","copy","manual","pipeline"]
        for mode in modes:
            name = key+"-"+mode
            work = out/name
            work.mkdir()
            try:
                func = probe(shape,mode,"stride")
                row = compile_case(work,func,inc)
            except Exception as exc:
                row = dict(exception=str(exc)[-1200:])
            rows[name] = row
            save(work/"result.json",row)
            print(name,row.get("mmac",row.get("errors",{}).get("first",row.get("exception"))),flush=True)
    save(out/"capabilities.json",rows)
    if rows["M04-direct"].get("mmac"):
        for name in ("aligned","stride","peel","full"):
            dims = (256,1024,512,32,64,16,128) if name=="aligned" else shapes["M04"]
            cases[name] = probe(dims,"direct",name)
        time_regions(cases,out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    run(cli.parse_args().out.resolve())
