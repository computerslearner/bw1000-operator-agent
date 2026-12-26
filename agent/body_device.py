"""Run previously prepared body proposals on a newly admitted physical card."""
from pathlib import Path
import shutil

from agent.body_prepare import CASES, arguments, scope
from agent.body_search import compare, search
from agent.generation import read
from agent.source_scoring import receipt, bound
from agent.v2_suite import admitted
from optimization.device_worker import compile_package, input_geometry, score
from optimization.jobs import device_slot, run_stage
from runner.observation import observation_task
from runner.contract import report_run_id
from runner.device import verify_assigned_device
from runner.process import save


def transfer_requests(old, new):
    refs=[]
    for req in sorted(old.glob("turn-*/request.json")):
        origin=req.parent
        state=read(origin/"request-state.json")
        if (state["status"] not in ("parsed","invalid_response") or
                any(receipt(origin/(k+".json"))["sha256"]!=state[k+"_sha256"]
                    for k in ("request","response"))):
            raise ValueError("invalid original dispatch")
        target=new/origin.name
        target.mkdir(exist_ok=True)
        for name in ("request.json","response.json","request-state.json"):
            src,dst=origin/name,target/name
            if not dst.exists():
                shutil.copyfile(src,dst)
            if src.read_bytes()!=dst.read_bytes():
                raise ValueError("changed transferred dispatch")
            refs.append(receipt(src))
    return refs


def bind(prior, root, key, arm, device):
    t=scope(prior,root,key,arm)
    old=t.out
    t.pci=device["pci_bus_id"]
    dest=root.resolve()/("pci-"+t.pci.replace(":","_"))
    t.out=dest/key/arm
    (t.out/"admissions").mkdir(parents=True,exist_ok=True)
    frozen=read(old/"plan.json")
    if device["name"]!=t.base["device"]["name"]:
        raise ValueError("different hardware model")
    with admitted(t.out,t.pci):
        import torch
        hw=torch.cuda.get_device_properties(0)
        if hw.gcnArchName!=t.facts["hardware"]["arch"] or hw.multi_processor_count!=80:
            raise ValueError("unexpected physical target")
    spec=dict(frozen,pci=t.pci,device=device,origin=receipt(old/"plan.json"),
              binding=receipt(Path(__file__)),requests=transfer_requests(old,t.out))
    path=t.out/"plan.json"
    if path.exists() and read(path)!=spec:
        raise ValueError("new device protocol changed")
    if not path.exists():
        save(path,spec)
    # The bootstrap record only contains input/toolchain context. Remove all old timing.
    fields=("task_key","task_hash","shape_spec","inputs","plan","launch_binding","scorer_memory")
    bootstrap={k:t.base[k] for k in fields}
    bootstrap["device"]=device
    ctx=t.out/"context.json"
    if not ctx.exists():
        save(ctx,bootstrap)
    if read(ctx)!=bootstrap:
        raise ValueError("context drift")
    task,_=observation_task(t.base,full=True)
    args=["--task",t.task,"--candidate-id",t.g0,"--scope","all","--shape-spec",t.base["shape_spec"]]
    for key,value in t.base["plan"].items():
        args.extend(["--"+key,str(value)])
    def initialize(work,*_):
        with admitted(t.out,t.pci), device_slot(wait_seconds=60) as slot:
            pkg=compile_package(work/"compile",t.parent,bootstrap,240,slot,
                                cases=input_geometry(task,bootstrap["inputs"]))
            return score(work/"score","runner.evaluate",args,report_run_id(),[pkg],bootstrap,240,
                         slot,cpu_affinity=[16])
    refs=dest/"references"/t.task
    refs.mkdir(parents=True,exist_ok=True)
    path,trial=run_stage(refs,"start",args,initialize,maximum_attempts=1)
    if (trial["device"]!=device or trial["status"]!="provisional_pass"
            or trial["source_candidate_id"]!=t.g0
            or any(trial[k]!=t.base[k] for k in (*fields,"timing_protocol_id","tolerance_record"))):
        raise ValueError("invalid new G0")
    t.base=trial
    t.state["spec"]["baseline"]=receipt(path)
    t.state["candidates"]={}
    expected={t.g0:t.graphs}
    for v in t.priors.values():
        expected[v["cid"]]=read(bound(v["result"]))["graphs"]
    for cid,graphs in expected.items():
        proof,data,actual=t.measure(dest/"references"/t.task,"baseline-"+cid,cid)
        if data["status"]!="provisional_pass" or actual!=graphs:
            raise ValueError("fresh baseline disagrees with original device graph")
        if cid==t.g0:
            t.base=data
            t.state["spec"]["baseline"]=proof
        print(t.task,"confirmed",t.pci,cid[:10],flush=True)
    return t


if __name__=="__main__":
    args=arguments()
    device=verify_assigned_device()
    for key in CASES if args.key=="all" else [args.key]:
        t=bind(args.prior,args.root,key,args.arm,device)
        if not (t.out/"result.json").exists():
            search(t,args.arm)
        if all((t.out.parent/a/"result.json").exists() for a in ("feedback","blind")):
            if not any((t.out.parent/a/"ablation.json").exists() for a in ("feedback","blind")):
                compare(t)
