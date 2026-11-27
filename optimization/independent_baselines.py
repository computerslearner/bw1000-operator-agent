"""Verify frozen registered implementations on evaluator-owned, held-out engineering cases."""
import argparse
import os
import time
from pathlib import Path

import torch

from analysis.study_summary import geometric
from optimization.jobs import device_slot
from optimization.library_baselines import library_call
from optimization.native_baselines import NATIVE
from optimization.thesis_study import plan, record
from runner.compiler import build_shapes
from runner.contract import ROOT
from runner.device import verify_assigned_device
from runner.environment import pci_load_window
from runner.observation import digest
from runner.process import save
from runner.task_registry import get_task_adapter
from runner.timing import benchmark_weekly_pair
from runner.weekly import check_call, check_lifecycle, make_timed_calls, tensor_hash


def freeze(folder):
    protocol = plan(folder)
    target = folder / "independent-baselines"
    target.mkdir(mode=0o700, exist_ok=True)
    path = target / "freeze.json"
    shapes = {
        1: [[384], [83840], [2053], [1245191]],
        2: [[8, 192], [64, 1536], [13, 769], [193, 3073]],
        3: [[96, 96, 96], [384, 384, 384], [48, 768, 192], [113, 197, 147]],
    }
    spec = {"scope":"held-out engineering verification","study_sha256":digest(folder/"protocol.json"),
            "runner_sha256":digest(Path(__file__)),"cpu":[16],"seeds":[4081,6007],
            "patterns":["uniform","zeros","tail_probe"],"timing_seed":4081,"tasks":{}}
    for key in protocol["tasks"]:
        adapter = get_task_adapter(key)
        axes = adapter.task.dimensions
        dev, policy = adapter.load_contract("all")
        selected = shapes[len(axes)]
        prior = {tuple(row[k] for k in axes) for row in dev}
        prior.update(tuple(s) for s in protocol["holdout"].get(key,[]))
        if any(tuple(s) in prior for s in selected):
            raise ValueError("engineering verification shape overlaps an existing study shape")
        baseline = record(folder/(key+".baseline.json"))
        spec["tasks"][key] = {"axes":list(axes),"shapes":selected,"candidate":baseline["candidate"],
                              "plan":baseline["plan"],"binding":protocol["baselines"][key],"tolerance":policy["tolerance"]}
    if path.exists():
        stored = record(path)
        if {k:v for k,v in stored.items() if k!="registered_unix"} != spec:
            raise ValueError("evaluator-only verification plan changed")
    else:
        save(path,{**spec,"registered_unix":time.time()})
    return path


@torch.inference_mode()
def measure(target, key, spec):
    contract = spec["tasks"][key]
    task = get_task_adapter(key).task
    binding = contract["binding"]
    source = ROOT / binding["source"]
    if digest(source)!=binding["sha256"] or digest(task.directory/"reference.py")!=binding["reference_sha256"]:
        raise ValueError("frozen source or reference changed")
    work = target / key
    work.mkdir(exist_ok=True)
    path = work / "report.json"
    receipt = digest(target/"freeze.json")
    if path.exists():
        stored=record(path)
        if stored["freeze_sha256"]!=receipt:
            raise ValueError("original verification changed")
        if stored["status"] in ("measured","correctness_failed"):
            return stored
    result={"task":key,"candidate":contract["candidate"],"freeze_sha256":receipt,"checks":[],
            "shapes":{},"status":"checking","inputs":{}}
    atol, rtol = (contract["tolerance"][k] for k in ("atol","rtol"))
    if key in NATIVE:
        label, native = NATIVE[key]
    else:
        label = "contract-matched PyTorch library path"
        def native(*values):
            return library_call(key,values)
    result["native"]=label
    with device_slot(wait_seconds=900):
        dev = result["device"] = verify_assigned_device()
        result["cpu"] = sorted(os.sched_getaffinity(0))
        if result["cpu"] != spec["cpu"]:
            raise ValueError("verification CPU affinity differs")
        result["load_before"] = pci_load_window(dev["pci_bus_id"])
        rows=[dict(zip(contract["axes"],shape)) for shape in contract["shapes"]]
        kernels,result["compile"]=build_shapes(source,[task.shape_key(r) for r in rows],contract["plan"],work/"kernels")
        for i,row in enumerate(rows):
            def candidate(*values):
                return make_timed_calls(task,kernels,row,values,poison_output=True)[1]()
            cases=[("uniform",seed) for seed in spec["seeds"]]+[("zeros",0),("tail_probe",0)]
            for pattern,seed in cases:
                cpu=task.reference.make_inputs({**row,"pattern":pattern,"seed":seed})
                case_id=f"H{i+1}-{pattern}-{seed}"
                result["inputs"][case_id]=tensor_hash(*cpu)
                inputs=tuple(t.to("cuda") for t in cpu)
                for implementation,call in (("candidate",candidate),("native",native)):
                    check=check_call(task,call,inputs,atol=atol,rtol=rtol)
                    result["checks"].append({"case_id":case_id,"implementation":implementation,**check})
                    if pattern=="uniform" and seed==spec["timing_seed"]:
                        check=check_lifecycle(task,call,inputs,atol=atol,rtol=rtol)
                        result["checks"].append({"case_id":case_id+"-lifecycle","implementation":implementation,**check})
        valid={impl:all(c["status"]=="provisional_pass" for c in result["checks"] if c["implementation"]==impl)
               for impl in ("candidate","native")}
        result["valid"]=valid
        if valid["candidate"]:
            for i,row in enumerate(rows):
                case={**row,"pattern":"uniform","seed":spec["timing_seed"]}
                cpu=task.reference.make_inputs(case)
                if tensor_hash(*cpu)!=result["inputs"][f"H{i+1}-uniform-{spec['timing_seed']}"]:
                    raise ValueError("timing input differs from validated data")
                inputs=tuple(t.to("cuda") for t in cpu)
                reference,candidate=make_timed_calls(task,kernels,row,inputs)
                timings={"contract_reference":benchmark_weekly_pair(reference,candidate)}
                if valid["native"]:
                    timings["native"]=benchmark_weekly_pair(lambda:native(*inputs),candidate)
                result["shapes"][f"H{i+1}"]=timings
            result["status"]="measured"
        else:
            result["status"]="correctness_failed"
        result["load_after"]=pci_load_window(dev["pci_bus_id"])
        save(path,result)
    return result


def run(folder):
    freeze_path=freeze(folder)
    target=freeze_path.parent
    spec=record(freeze_path)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    rows=[]
    for key in spec["tasks"]:
        result=measure(target,key,spec)
        path=target/key/"report.json"
        ratios={}
        for name in ("contract_reference","native"):
            values=[v[name]["wall_speedup"] for v in result["shapes"].values() if name in v]
            if values and len(values)==len(spec["tasks"][key]["shapes"]):
                ratios[name]={"geomean":geometric(values),"minimum":min(values)}
        failures=[{"case_id":c["case_id"],"implementation":c["implementation"],"status":c["status"]}
                  for c in result["checks"] if c["status"]!="provisional_pass"]
        rows.append({"task":key,"status":result["status"],"checks_per_implementation":len(result["checks"])//2,
                     "failures":failures,"ratios":ratios,"report":str(path),"sha256":digest(path)})
        save(target/"results.json",{"freeze_sha256":digest(freeze_path),"expected":len(spec["tasks"]),"rows":rows})
        print(key,result["status"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",type=Path)
    folder=cli.parse_args().study.resolve()
    with device_slot(folder/".independent-baselines.lock"):
        run(folder)
