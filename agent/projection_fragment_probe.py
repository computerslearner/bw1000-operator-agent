"""Check a generated reduction before running its complete fused operator."""
import json
import textwrap
from pathlib import Path

from agent.generation_evidence import checked, read, ref
from agent.projection_fragment import sha, validate
from runner.contract import ROOT
from runner.process import save

CASES = ((3,45,159,4),(3,87,525,8),(1,7,19,8))
PREFIX = "GROUPED_FRAGMENT="
PROBE = '''import tilelang
import tilelang.language as T
import torch

def build(M,N,K,groups,threads):
    depth = 32 if groups == 8 else 16
    @T.prim_func
    def product(A:T.Tensor((M,K),"float16"), B:T.Tensor((K,N),"float16"), Out:T.Tensor((M,N),"float32")):
        with T.Kernel(T.ceildiv(M*N,threads),threads=threads) as bx:
            acc = T.alloc_fragment((threads,), "float32")
            T.clear(acc)
{body}
            for t in T.Parallel(threads):
                idx = bx * threads + t
                if idx < M*N:
                    Out[idx//N,idx%N] = acc[t]
    return tilelang.compile(product,target={{"kind":"hcu","mcpu":torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]}})
'''

def run_worker(threads):
    import torch
    from agent.generation_abi_validation import kernel_only_guard
    from runner.compiler import load_candidate
    from runner.device import verify_assigned_device
    torch.set_num_threads(1)
    rows=[]
    module=load_candidate(Path("/probe.py"))
    for m,n,k,groups in CASES:
        depth = 32 if groups == 8 else 16
        rng=torch.Generator().manual_seed(6011+k)
        a=torch.randn(m,k,generator=rng).half()
        b=torch.randn(k,n,generator=rng).half()
        partial=torch.zeros(groups,m,n)
        for j in range(k):
            partial[j//depth%groups].add_(a[:,j,None].float()*b[j,None,:].float())
        expected=torch.zeros(m,n)
        for group in partial:
            expected.add_(group)
        x,y=a.cuda(),b.cuda()
        pad=torch.full((m*n+2*threads,),float("inf"),device="cuda")
        out=pad[threads:threads+m*n].view(m,n)
        out.fill_(float("nan"))
        row=dict(shape=[m,n,k],groups=groups,depth=depth)
        try:
            op=module.build(m,n,k,groups,threads)
            with kernel_only_guard():
                op(x,y,out)
            torch.cuda.synchronize()
            mismatch=out.cpu()!=expected
            row.update(bad=int(mismatch.sum()),guards=bool(torch.isposinf(pad[:threads]).all() and torch.isposinf(pad[-threads:]).all()),
                       inputs_unchanged=torch.equal(x.cpu(),a) and torch.equal(y.cpu(),b))
        except Exception as exc:
            row["error"]=type(exc).__name__+": "+str(exc)[-900:]
        rows.append(row)
    return dict(pci=verify_assigned_device()["pci_bus_id"],rows=rows)

def verdict(raw):
    if [(r["shape"],r["groups"],r["depth"]) for r in raw["rows"]] != [(list(c[:3]),c[3],32 if c[3]==8 else 16) for c in CASES]:
        raise ValueError("fragment probe cases changed")
    return all(row.get("bad")==0 and row.get("guards") is True and row.get("inputs_unchanged") is True for row in raw["rows"])

def verify(work,state,candidate):
    from runner.device import assigned_pci_bus_id
    receipt=read(work/"fragment-probe.json")
    log=checked(receipt["log"])
    result,=[json.loads(l[len(PREFIX):]) for l in log.read_text().splitlines() if l.startswith(PREFIX)]
    if (receipt["worker"]!=ref(Path(__file__)) or receipt["candidate"]!=candidate.id or receipt["plan"]!=state["plan"]
            or checked(receipt["source"])!=work/"fragment-probe/probe.py" or result!=receipt["observation"]
            or result["pci"]!=(state.get("validation_pci") or assigned_pci_bus_id())):
        raise ValueError("fragment probe binding mismatch")
    if not verdict(result):
        raise ValueError("grouped reduction probe failed: "+json.dumps(result["rows"])[:1500])

def check(work,state,candidate):
    from optimization.candidates import CandidateStore
    from optimization.device_worker import container,run_container
    from optimization.jobs import device_slot
    parent=CandidateStore().load(candidate.manifest["parent_id"])
    proposal=json.loads(read(work/"response.json")["choices"][0]["message"]["content"])
    _,body=validate(proposal,parent.files[parent.manifest["entry"]].decode())
    directory=work/"fragment-probe"
    cmd,bind=container(directory,memory="4g")
    source=directory/"probe.py"
    code=PROBE.format(body=textwrap.indent(body," "*12))
    if (work/"fragment-probe.json").exists():
        if sha(code)!=ref(source)["sha256"]:
            raise ValueError("cached fragment harness changed")
    else:
        source.write_text(code)
        bind(source,"/probe.py")
        bind(ROOT/"agent",ROOT/"agent")
        with device_slot(wait_seconds=900) as fd:
            log=run_container(directory,cmd,["-m","agent.projection_fragment_probe",str(state["plan"]["threads"])],180,fd)
        observed,=[json.loads(l[len(PREFIX):]) for l in log.read_text().splitlines() if l.startswith(PREFIX)]
        save(work/"fragment-probe.json",dict(candidate=candidate.id,plan=state["plan"],observation=observed,log=ref(log),
                                             worker=ref(Path(__file__)),source=ref(source)))
    verify(work,state,candidate)

if __name__=="__main__":
    import sys
    print(PREFIX + json.dumps(run_worker(int(sys.argv[1])),allow_nan=False))
