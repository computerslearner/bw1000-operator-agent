"""Compile and validate explicit extra shapes before exposing them to runtime dispatch."""
import argparse
import json
import math
import time
from pathlib import Path


def validate_worker(request_path):
    import torch
    from runner.device import verify_assigned_device
    from runner.device_package import LaunchGraph
    from runner.observation import digest
    from runner.process import save
    from runner.task_registry import get_task_adapter
    from runner.weekly import check_call, check_lifecycle
    request=json.loads(request_path.read_bytes());task=get_task_adapter(request["task"]).task
    package=json.loads(Path(request["package"]["path"]).read_bytes())
    if digest(Path(request["package"]["path"]))!=request["package"]["sha256"]:raise ValueError("specialization package changed")
    checks=[]
    for key,case in package["cases"].items():
        graph=LaunchGraph(case["graph"],case["io"])
        def function(*inputs):
            dims,dtype=case["io"][-1]
            output=torch.empty(dims,dtype=getattr(torch,dtype),device=inputs[0].device)
            graph(*inputs,output)
            return output
        dims=dict(zip(task.dimensions,case["shape"]))
        for pattern,seed in [("uniform",17),("uniform",29),("uniform",2026),("zeros",17),("tail_probe",17)]:
            row={**dims,"pattern":pattern,"seed":seed}
            inputs=tuple(x.to("cuda") for x in task.reference.make_inputs(row))
            result=check_call(task,function,inputs,atol=task.atol,rtol=task.rtol)
            if result["status"]!="provisional_pass":raise ValueError("specialization correctness failed: "+str(result))
            checks.append({"shape":key,"pattern":pattern,"seed":seed,"status":result["status"]})
        inputs=tuple(x.to("cuda") for x in task.reference.make_inputs({**dims,"pattern":"uniform","seed":17}))
        result=check_lifecycle(task,function,inputs,atol=task.atol,rtol=task.rtol)
        if result["status"]!="provisional_pass":raise ValueError("specialization lifecycle failed")
        checks.append({"shape":key,"pattern":"lifecycle","seed":17,"status":result["status"]})
    report={"status":"provisional_pass","task":request["task"],"task_hash":request["task_hash"],
            "candidate":request["candidate"],"source_evaluation":request["source_evaluation"],"package":request["package"],
            "device":verify_assigned_device(),"validated_shapes":sorted(package["cases"]),"checks":checks,"normal_benchmark":False}
    save(Path("/specialization-output/validation.json"),report)
    print("SPECIALIZATION_RESULT="+json.dumps({"status":report["status"],"checks":len(checks)}))


def specialize(catalog_path, shapes, work):
    from agent.source_scoring import bound, receipt
    from optimization.candidates import CandidateStore
    from optimization.device_worker import compile_package, container, run_container
    from optimization.jobs import device_slot
    from runner.contract import ROOT
    from runner.process import save
    from runner.task_registry import get_task_adapter
    work=Path(work).resolve();work.mkdir(parents=True,exist_ok=True);target=work/"result.json"
    catalog_path=Path(catalog_path).resolve();catalog=json.loads(catalog_path.read_bytes())
    identity={"catalog":receipt(catalog_path),"shapes":shapes}
    if target.exists():
        result=json.loads(target.read_bytes())
        if result["identity"]!=identity:raise ValueError("specialization identity changed")
        bound(result["catalog"]);return result
    if (work/"intent.json").exists():raise RuntimeError("specialization dispatch is unresolved")
    task=get_task_adapter(catalog["task"]).task
    entry=next(r for r in catalog["entries"] if r["key"]==catalog["fixed_key"])
    report=json.loads(bound(entry["evaluation"]).read_bytes());cases={}
    for shape in shapes:
        if len(shape)!=len(task.dimensions) or any(type(n) is not int or not 1<=n<=2048 for n in shape) or math.prod(shape)>2048**3:
            raise ValueError("extra shape exceeds bounded development geometry")
        row={**dict(zip(task.dimensions,shape)),"pattern":"uniform","seed":17}
        values=task.reference.make_inputs(row)
        io=[[list(x.shape),str(x.dtype).removeprefix("torch.")] for x in values]
        io.append([list(task.output_shape(values)),task.output_dtype])
        key="x".join(map(str,shape));cases[key]={"key":key,"shape":list(shape),"io":io}
    if not cases:raise ValueError("specialization needs at least one shape")
    save(work/"intent.json",identity)
    with device_slot(wait_seconds=900) as slot:
        package=compile_package(work/"compile",CandidateStore().load(entry["candidate"]),report,240,slot,cases=cases)
        request={"task":catalog["task"],"task_hash":catalog["task_hash"],"candidate":entry["candidate"],
                 "source_evaluation":entry["evaluation"],"package":receipt(package)}
        request_path=work/"request.json";save(request_path,request)
        out=work/"output";out.mkdir(exist_ok=True)
        command,bind=container(work/"validate",memory="4g");command+=["--cpuset-cpus","16"]
        bind(ROOT/"agent",ROOT/"agent");bind(ROOT/"tasks",ROOT/"tasks")
        bind(package,package);bind(request_path,"/specialization-request.json")
        bind(out,"/specialization-output",readonly=False)
        bind(package,Path("/opt/hlk-device-packages")/package.name)
        log=run_container(work/"validate",command,["-m","optimization.runtime_specialization","--worker","/specialization-request.json"],120,slot)
    if not any(line.startswith("SPECIALIZATION_RESULT=") for line in log.read_text().splitlines()):
        raise RuntimeError("missing specialization worker receipt")
    validation=json.loads((out/"validation.json").read_bytes())
    if validation["device"]["pci_bus_id"]!=catalog["device_pci_bus_id"]:raise ValueError("specialization device changed")
    extra={**entry,"key":entry["key"]+"-extra-"+request["package"]["sha256"][:12],
           "package":request["package"],"specialization_validation":receipt(out/"validation.json"),
           "prediction_scope":"source development observations; added shapes have correctness evidence only"}
    updated={**catalog,"entries":[*catalog["entries"],extra],"specialization_parent":identity["catalog"]}
    path=work/"catalog.json";save(path,updated)
    result={"identity":identity,"catalog":receipt(path),"validation":receipt(out/"validation.json"),"status":"provisional_pass","formal_performance_eligible":False}
    save(target,result);return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("--worker",type=Path)
    cli.add_argument("--catalog",type=Path);cli.add_argument("--shape",nargs="+",type=int);cli.add_argument("--directory",type=Path)
    args=cli.parse_args()
    if args.worker:validate_worker(args.worker)
    else:print(json.dumps(specialize(args.catalog,[args.shape],args.directory)))
