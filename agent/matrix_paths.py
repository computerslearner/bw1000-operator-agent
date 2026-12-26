"""Full-call M04 path comparisons against a read-only release. No model credit."""
import argparse
from pathlib import Path

from agent.body_search import check
from agent.inherited_search import timing, verify
from agent.matrix_sweep import bind, build, freeze, frozen, screen, source, PLAIN
from agent.source_scoring import receipt
from analysis.exploration_replay import RELEASE
from optimization.matrix_actions import materialize
from optimization.matrix_branch import launch, resolve
from runner.device import verify_assigned_device

DIRECT = """for ko in T.serial(steps):
    a = T.alloc_fragment((bm,bk),"float16")
    b = T.alloc_fragment((bk,bn),"float16")
    T.copy(A[by*bm:(by+1)*bm,ko*bk:(ko+1)*bk],a)
    T.copy(B[ko*bk:(ko+1)*bk,bx*bn:(bx+1)*bn],b)
    T.gemm(a,b,acc)"""
SHARED = DIRECT.replace("alloc_fragment","alloc_shared")
MANUAL = SHARED.replace("T.gemm(a,b,acc)", """af = T.alloc_fragment((bm,bk),"float16")
    bf = T.alloc_fragment((bk,bn),"float16")
    for u,v in T.Parallel(bm,bk):
        af[u,v] = a[u,v]
    for u,v in T.Parallel(bk,bn):
        bf[u,v] = b[u,v]
    T.gemm(af,bf,acc)""")
PATHS = {"direct":DIRECT,"shared":SHARED,"manual":MANUAL}


def run(release,out,*,paths=PATHS,entrypoint=Path(__file__)):
    if receipt(release)["sha256"] != RELEASE:
        raise ValueError("wrong development release")
    t,entry = frozen(release,PLAIN)
    t.target = "M04"
    old = entry["final"]
    dims = t.dims[t.target]
    cfg = launch(resolve(source(t,old),dims))
    if cfg != [32,64,16,128] or list(dims) != [257,1025,513]:
        raise ValueError("unexpected base")
    candidates = {}
    seen = set()
    for name,body in paths.items():
        sig,loop = materialize(t.target,dims,cfg,body,seen)
        seen.add(sig)
        candidates[name] = build(t,old,{t.target:(cfg,loop)})
    device = verify_assigned_device()
    out.mkdir(exist_ok=True,parents=True)
    freeze(out/"plan.json",dict(device=device,code=receipt(Path(__file__)),release=receipt(release),
           g0=t.g0,base=old,candidates=candidates,config=cfg,origin="fixed",model_calls=0,
           driver=receipt(entrypoint),loops=paths,
           formal_performance_eligible=False))
    _,base = bind(t,entry,device,out)
    print("base",timing(base)[t.target],flush=True)
    eligible = {}
    history = {}
    for name,cid in candidates.items():
        work = out/name
        row = screen(t,work,cid,old,entry["expected"],[t.target])
        freeze(work/"result.json",row)
        history[name] = receipt(work/"result.json")
        print(name,row.get("rows",row.get("error")),flush=True)
        if "rows" in row:
            stats = row["rows"][t.target]
            if stats["iqr"] <= .10:
                eligible[name] = stats["vs_base"]
    if not eligible:
        raise ValueError("no stable path")
    name = max(eligible,key=eligible.get)
    cid = candidates[name]
    paired = check(t,out/"independent",old,cid)
    decision = paired["decision"]["shapes"][t.target]
    print("paired",name,decision,flush=True)
    from agent.generation import read
    graphs = read(out/name/"result.json")["graphs"]
    repeat,data = verify(t,out,cid,graphs,"repeat")
    freeze(out/"result.json",dict(plan=receipt(out/"plan.json"),history=history,selected=name,
           paired=paired,repeat=repeat,torch=timing(data)[t.target],formal_performance_eligible=False))
    print("repeat",timing(data)[t.target],flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("release",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    run(args.release.resolve(),args.out.resolve())
