"""Frozen, bounded BW1000 engineering workloads using reviewed registered sources only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from runner.contract import ROOT
from runner.observation import digest
from runner.process import save, run_command
from runner.workload_protocol import resource_preflight, noise_gate


def freeze(folder):
    folder=folder.resolve();path=folder/"protocol.json"
    config=json.loads((ROOT/"configs/bw1000_workloads.json").read_bytes())
    sources=[ROOT/p for p in ("configs/bw1000_workloads.json","runner/workload_protocol.py","runner/workload_measure.py","optimization/workload_study.py","optimization/fusion_library_check.py","optimization/library_baselines.py","optimization/native_baselines.py","optimization/rounding_audit.py","runner/compiler.py","runner/weekly.py","runner/timing.py","runner/device.py","runner/device_pool.py","runner/environment.py","runner/workload_hardware.py","scripts/probe_workload.cpp")]
    from runner.task_registry import get_task_adapter
    for key in config["tasks"]:
        a=get_task_adapter(key);sources.append(ROOT/a.default_source)
        sources.extend(p for p in a.task.directory.iterdir() if p.is_file())
    value={"config":config,"source_hashes":{str(p.relative_to(ROOT)):digest(p) for p in sources},
           "git":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
           "hardware_sha256":digest(folder/"hardware/hardware.json"),
           "selection_sha256":digest(folder/"device-selection.json"),
           "pci":json.loads((folder/"device-selection.json").read_bytes())["selected"]["pci_bus_id"]}
    if path.exists():
        old=json.loads(path.read_bytes())
        if {k:v for k,v in old.items() if k!="frozen_unix"}!=value:raise ValueError("frozen workload source/configuration changed")
        return old
    value["frozen_unix"]=time.time()
    for p in sources:
        target=folder/"source"/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(p.read_bytes())
    save(path,value);return value


def baseline(key):
    from optimization.fusion_library_check import vendor_rms_fp32
    from optimization.native_baselines import NATIVE
    import torch
    if key=="residual_rmsnorm_v1":return vendor_rms_fp32
    if key=="matmul_bias_silu_v1":
        return lambda a,b,bias:torch.nn.functional.silu((torch.mm(a,b).float()+bias.float()).half().float()).half()
    return NATIVE[key][1]


def variants(key,shape,config):
    if key=="residual_rmsnorm_v1":
        return [(p["strategy"]+str(p["threads"]),p) for p in config["norm_variants"] if shape in [[1,3584],[128,3584]] or p["threads"]==128]
    return [("registered",{"block":256,"threads":128})]


def worker(folder,key,shape,phase):
    import torch
    from runner.device import verify_assigned_device
    from runner.environment import pci_load_window
    from runner.task_registry import get_task_adapter
    from runner.weekly import check_call,check_lifecycle,tensor_hash
    from runner.workload_measure import normal_pair,allocation,build_trusted,candidate_call,residual_witness,gemm_witness
    spec=freeze(folder);config=spec["config"]
    os.sched_setaffinity(0,config["cpu"]);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_tf32=False
    device=verify_assigned_device()
    if device["pci_bus_id"]!=spec["pci"]:raise ValueError("workload moved to another physical card")
    work=folder/phase/key/("x".join(map(str,shape)));work.mkdir(parents=True,exist_ok=True)
    report=work/"report.json"
    if report.exists():raise ValueError("worker observation already exists")
    adapter=get_task_adapter(key);task=adapter.task
    result={"run_id":f"batch01/{phase}/{key}/"+"x".join(map(str,shape)),"protocol_sha256":digest(folder/"protocol.json"),
        "task":key,"shape":shape,"axes":task.dimensions,"device":device,"cpu":sorted(os.sched_getaffinity(0)),
        "precision":{"input":task.input_dtype,"output":task.output_dtype,"numeric_profile":task.numeric_profile,
                     "allow_fp16_reduced_precision_reduction":False,"allow_tf32":False},
        "checks":[],"inputs":[],"builds":{},"timings":{},"allocations":{},"status":"started","promotion":False}
    save(report,result)
    try:
        result["load_before"]=pci_load_window(device["pci_bus_id"],samples=5)
        free,total=torch.cuda.mem_get_info();result["resource_preflight"]=resource_preflight(key,shape,free_bytes=free)
        if not result["resource_preflight"]["admitted"]:
            result["status"]="resource_not_admitted";save(report,result);return
        row=dict(zip(task.dimensions,shape));dims=tuple(shape)
        source=ROOT/adapter.default_source
        functions={"contract":task.reference.reference,"mature":baseline(key)}
        for name,plan in variants(key,shape,config):
            kernel,builds=build_trusted(source,shape,plan,work/"compiled"/name)
            result["builds"][name]={"plan":plan,"stages":builds}
            # Output shape does not depend on the values; create the closure after input preparation below.
            functions[name]=kernel
        names=[x for x in functions if x not in ("contract","mature")]
        patterns=[("uniform",s) for s in config["inputs"]["seeds"]]+[("zeros",0),("tail_probe",0)]
        for pattern,seed in patterns:
            cpu=task.reference.make_inputs({**row,"pattern":pattern,"seed":seed})
            input_id=tensor_hash(*cpu)
            result["inputs"].append({"pattern":pattern,"seed":seed,"sha256":input_id,"shapes":[list(v.shape) for v in cpu],
                                      "strides":[list(v.stride()) for v in cpu],"generator":"bound task reference.make_inputs"})
            values=tuple(v.to("cuda") for v in cpu)
            calls={name:(candidate_call(task,fn,values,poison=True) if name in names else fn) for name,fn in functions.items()}
            for name,fn in calls.items():
                checked=check_call(task,fn,values,atol=task.atol,rtol=task.rtol)
                result["checks"].append({"implementation":name,"pattern":pattern,"seed":seed,**checked})
                if pattern=="uniform" and seed==2026:
                    checked=check_lifecycle(task,fn,values,atol=task.atol,rtol=task.rtol)
                    result["checks"].append({"implementation":name,"pattern":"lifecycle","seed":seed,**checked})
            if pattern=="uniform" and seed==2026:
                timing_cpu=cpu
                path=work/"timing-input.pt";torch.save(dict(zip(task.input_names,cpu)),path)
                result["timing_input"]={"path":str(path),"sha256":digest(path),"input_sha256":input_id}
            save(report,result)
        values=tuple(v.to("cuda") for v in timing_cpu)
        calls={name:(candidate_call(task,fn,values) if name in names else fn) for name,fn in functions.items()}
        if key=="residual_rmsnorm_v1":
            result["rounding"]=residual_witness(shape,calls,task.reference.reference)
            exact={name:v["exact_pass"] for name,v in result["rounding"]["implementations"].items()}
        elif key=="matmul_bias_silu_v1":
            result["rounding"]=gemm_witness(shape,calls,task.reference.reference)
            exact={name:all(v["implementations"][name]["exact_pass"] for v in result["rounding"].values()) for name in calls}
        else:exact={name:True for name in calls}
        valid={name:exact.get(name,False) and all(c["status"]=="provisional_pass" for c in result["checks"] if c["implementation"]==name) for name in calls}
        result["valid"]=valid
        result["status"]="checked";save(report,result)
        if not valid["mature"]:
            result["mature_rejected"]=True
            # Keep the failed strong path visible; the contract remains an independently checked fallback.
            timing_base="contract"
        else:timing_base="mature"
        base=lambda:calls[timing_base](*values)
        result["timing_baseline"]=timing_base
        windows=[]
        for window in range(config["gates"]["maximum_windows"]):
            controls=[normal_pair(base,base) for _ in range(2)]
            gate=noise_gate(controls)
            windows.append({"id":window,"load":pci_load_window(device["pci_bus_id"],samples=5),"controls":controls,"gate":gate})
            result["windows"]=windows;save(report,result)
            if gate["passed"]:break
        result["performance_window_qualified"]=windows[-1]["gate"]["passed"]
        for name,fn in calls.items():
            if not valid[name]:continue
            call=lambda f=fn:f(*values)
            result["allocations"][name]=allocation(call)
            result["timings"][name]=normal_pair(base,call)
            save(report,result)
        result["load_after"]=pci_load_window(device["pci_bus_id"],samples=5)
        result["status"]="measured_development" if result["performance_window_qualified"] else "diagnostic_unqualified"
        print(json.dumps({"run_id":result["run_id"],"status":result["status"],"valid":valid,"report":str(report)}),flush=True)
    except Exception:
        result["status"]="failed";result["error"]=traceback.format_exc();raise
    finally:
        save(report,result)


def dispatch(folder,only=None,shape_filter=None,phase="screen"):
    from runner.device_pool import binding_environment
    spec=freeze(folder);selected=json.loads((folder/"device-selection.json").read_bytes())["selected"]
    rows=[]
    for key,shapes in spec["config"]["tasks"].items():
        if only and only!=key:continue
        for shape in shapes:
            if shape_filter and shape!=shape_filter:continue
            work=folder/phase/key/"x".join(map(str,shape));report=work/"report.json";receipt=work/"process.json"
            if not receipt.exists():
                if (work/"intent.json").exists():raise ValueError("unresolved dispatch; no blind retries")
                work.mkdir(parents=True,exist_ok=True)
                save(work/"intent.json",{"protocol_sha256":digest(folder/"protocol.json"),"task":key,"shape":shape,"phase":phase,"started_unix":time.time()})
                env=binding_environment(selected);env.update(TILELANG_DISABLE_CACHE="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
                command=[sys.executable,"-m","optimization.workload_study",str(folder),"--worker",key,"--shape",*map(str,shape),"--phase",phase]
                # run_command supplies a bounded process tree and saves the exact command and terminal status.
                process=run_command(command,work/"process.log",timeout_seconds=spec["config"]["budgets"]["process_timeout_seconds"],output_limit_bytes=4*2**20,env=env)
                process["command"]=command
                save(receipt,process)
            process=json.loads(receipt.read_bytes())
            value=json.loads(report.read_bytes()) if report.exists() else {}
            rows.append({"task":key,"shape":shape,"report":str(report),"sha256":digest(report) if report.exists() else None,
                         "status":value.get("status",process["status"]),"process":str(receipt)})
            save(folder/(phase+"-results.json"),{"protocol_sha256":digest(folder/"protocol.json"),"rows":rows})
            print(key,shape,rows[-1]["status"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("folder",type=Path)
    cli.add_argument("--freeze",action="store_true");cli.add_argument("--worker");cli.add_argument("--task");cli.add_argument("--shape",nargs="+",type=int)
    cli.add_argument("--phase",default="screen")
    args=cli.parse_args();folder=args.folder.resolve()
    if args.freeze:print(json.dumps({"protocol":str(folder/"protocol.json"),"sha256":digest(folder/"protocol.json") if (folder/"protocol.json").exists() else None,"pci":freeze(folder)["pci"]}))
    elif args.worker:
        import torch
        with torch.inference_mode():worker(folder,args.worker,args.shape,args.phase)
    else:
        from optimization.jobs import device_slot
        pci=freeze(folder)["pci"]
        lock=ROOT/"results/source_optimization"/(".card-"+pci.replace(":","_")+".lock")
        with device_slot(lock):dispatch(folder,args.task,args.shape,args.phase)
