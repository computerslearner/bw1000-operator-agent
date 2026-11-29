"""One bounded common-GEMM epilogue experiment; no expansion of the search matrix."""
import argparse,json,os,subprocess,sys,time,traceback
from pathlib import Path
from runner.contract import ROOT
from runner.observation import digest
from runner.process import save,run_command
from runner.workload_protocol import noise_gate,resource_preflight

TASK="matmul_bias_silu_v1"
SOURCE=ROOT/"kernels/hcu/matmul_epilogue_fp16.py"


def freeze(root):
    parent=ROOT/"results/engineering/bw1000_workloads/batch01"
    reports=[parent/"library-supplement"/TASK/f"{m}x18944x3584/report.json" for m in (1,128)]
    if not all(json.loads(p.read_bytes())["valid"]["fp32_library"] for p in reports):raise ValueError("parent must pass the actual geometry")
    files=[SOURCE,Path(__file__),ROOT/"runner/workload_measure.py",ROOT/"runner/workload_protocol.py",ROOT/"optimization/library_baselines.py",ROOT/"tasks"/TASK/"reference.py",ROOT/"tasks"/TASK/"tolerance_record.json"]
    spec={"id":"bw1000-epilogue01","scope":"one controlled source mechanism, development only","task":TASK,
          "shapes_M_N_K":[[1,18944,3584],[128,18944,3584]],"plan":{"block":256,"threads":128},
          "parent_reports":{str(p):digest(p) for p in reports},"parent_batch_protocol_sha256":digest(parent/"protocol.json"),
          "parent":"existing library_call FP32 GEMM + FP16 C + FP16 bias-add + FP32 SiLU + FP16 output",
          "common_gemm":"exact same eager library_product(a,b)=torch.mm(a.float(),b.float()) in both arms, conversions counted",
          "change":"replace five eager epilogue operations with one TileLang kernel preserving both FP16 boundaries",
          "primary":"complete normal-call amortized wall; input conversions, common GEMM, output/workspace allocations, all launches and dispatch included",
          "sampling":"runner.workload_measure.normal_pair: 9 balanced groups, 10 warmups, pilot-selected shared repeats 3..50, 15 separate diagnostic singles",
          "AA":{"controls_per_window":2,"maximum_windows":2,"max_drift":.1,"max_relative_iqr":.1,"minimum_gain":"max(3%,3*max_drift)","max_regression":.1},
          "phases":["screen","confirm1","confirm2"],"maximum_attempts_per_phase_shape":1,"timeout_seconds":420,
          "inputs":{"seeds":[17,29,2026],"patterns":["uniform","zeros","tail_probe"],"lifecycle":True,"exact_C_and_D_witness_each_shape":True},
          "resource":{"max_estimated_bytes":8*2**30,"max_free_fraction":.5},"cpu":[16],"new_model_calls":0,
          "pci":json.loads((root/"device-selection.json").read_bytes())["selected"]["pci_bus_id"],
          "source_hashes":{str(p.relative_to(ROOT)):digest(p) for p in files},
          "git":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
          "hardware_sha256":digest(root/"hardware/hardware.json"),"selection_sha256":digest(root/"device-selection.json")}
    path=root/"protocol.json"
    if path.exists():
        prior=json.loads(path.read_bytes())
        if {k:v for k,v in prior.items() if k!="frozen_unix"}!=spec:raise ValueError("epilogue frozen identity changed")
        return prior
    spec["frozen_unix"]=time.time()
    for p in files:
        dest=root/"source"/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
    save(path,spec);return spec


def prepare(root,shape,work):
    import torch
    from runner.compiler import load_candidate
    from runner.task_registry import get_task_adapter
    from runner.workload_measure import build_trusted,candidate_call
    task=get_task_adapter(TASK).task;module=load_candidate(SOURCE)
    payload=torch.load(ROOT/f"results/engineering/bw1000_workloads/batch01/screen/{TASK}/{shape[0]}x18944x3584/timing-input.pt",weights_only=True)
    values=tuple(payload[name].to("cuda") for name in task.input_names)
    kernel,builds=build_trusted(SOURCE,shape,{"block":256,"threads":128},work/"compiled")
    return task,values,{"contract":task.reference.reference,"parent":module.parent,"candidate":candidate_call(task,kernel,values)},builds


def worker(root,shape,phase):
    import torch
    from runner.device import verify_assigned_device
    from runner.environment import pci_load_window
    from runner.weekly import check_call,check_lifecycle,tensor_hash
    from runner.workload_measure import normal_pair,allocation,gemm_witness
    spec=freeze(root);os.sched_setaffinity(0,[16]);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False;torch.backends.cuda.matmul.allow_tf32=False
    work=root/phase/f"{shape[0]}x18944x3584";work.mkdir(parents=True,exist_ok=True)
    report=work/"report.json"
    if report.exists():raise ValueError("observation already exists")
    device=verify_assigned_device()
    if device["pci_bus_id"]!=spec["pci"]:raise ValueError("physical card changed")
    result={"phase":phase,"shape":shape,"device":device,"protocol_sha256":digest(root/"protocol.json"),"checks":[],"inputs":[],"timings":{},"status":"started","promotion":False}
    save(report,result)
    try:
        result["load_before"]=pci_load_window(spec["pci"],samples=5)
        result["resource_preflight"]=resource_preflight(TASK,shape,free_bytes=torch.cuda.mem_get_info()[0])
        if not result["resource_preflight"]["admitted"]:raise ValueError("resource admission failed")
        task,values,calls,builds=prepare(root,shape,work);result["builds"]=builds
        row=dict(zip(task.dimensions,shape))
        for pattern,seed in [("uniform",17),("uniform",29),("uniform",2026),("zeros",0),("tail_probe",0)]:
            cpu=task.reference.make_inputs({**row,"pattern":pattern,"seed":seed})
            args=tuple(x.to("cuda") for x in cpu);result["inputs"].append({"pattern":pattern,"seed":seed,"sha256":tensor_hash(*cpu)})
            for name,fn in calls.items():
                result["checks"].append({"implementation":name,"pattern":pattern,"seed":seed,**check_call(task,fn,args,atol=task.atol,rtol=task.rtol)})
                if seed==2026:result["checks"].append({"implementation":name,"pattern":"lifecycle",**check_lifecycle(task,fn,args,atol=task.atol,rtol=task.rtol)})
            save(report,result)
        result["rounding"]=gemm_witness(shape,calls,task.reference.reference)
        result["valid"]={name:all(c["status"]=="provisional_pass" for c in result["checks"] if c["implementation"]==name) and all(x["implementations"][name]["exact_pass"] for x in result["rounding"].values()) for name in calls}
        if not all(result["valid"].values()):result["status"]="correctness_rejected";return
        base=lambda:calls["parent"](*values);new=lambda:calls["candidate"](*values)
        windows=[]
        for index in range(2):
            controls=[normal_pair(base,base) for _ in range(2)]
            windows.append({"index":index,"controls":controls,"gate":noise_gate(controls),"load":pci_load_window(spec["pci"],samples=5)})
            if windows[-1]["gate"]["passed"]:break
        result["windows"]=windows
        result["allocations"]={name:allocation(lambda f=fn:f(*values)) for name,fn in calls.items()}
        result["timings"]["parent_vs_candidate"]=normal_pair(base,new)
        result["load_after"]=pci_load_window(spec["pci"],samples=5)
        result["status"]="measured_development" if windows[-1]["gate"]["passed"] else "diagnostic_unqualified"
        print(phase,shape,result["status"],result["timings"]["parent_vs_candidate"]["speedup"],flush=True)
    except Exception:
        result["status"]="failed";result["error"]=traceback.format_exc();raise
    finally:save(report,result)


def run(root):
    from runner.device_pool import binding_environment
    from optimization.jobs import device_slot
    spec=freeze(root);selected=json.loads((root/"device-selection.json").read_bytes())["selected"]
    lock=ROOT/"results/source_optimization"/(".card-"+spec["pci"].replace(":","_")+".lock")
    with device_slot(lock):
        rows=[]
        for phase in spec["phases"]:
            for shape in spec["shapes_M_N_K"]:
                work=root/phase/f"{shape[0]}x18944x3584";work.mkdir(parents=True,exist_ok=True)
                if (work/"intent.json").exists():raise ValueError("already dispatched; no blind retry")
                save(work/"intent.json",{"protocol_sha256":digest(root/"protocol.json"),"shape":shape,"phase":phase,"unix":time.time()})
                command=[sys.executable,"-m","optimization.epilogue_study",str(root),"--worker","--phase",phase,"--shape",*map(str,shape)]
                env=binding_environment(selected);env.update(TILELANG_DISABLE_CACHE="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
                proc=run_command(command,work/"process.log",timeout_seconds=spec["timeout_seconds"],output_limit_bytes=2**20,env=env)
                save(work/"process.json",{**proc,"command":command})
                p=work/"report.json";report=json.loads(p.read_bytes()) if p.exists() else {}
                rows.append({"phase":phase,"shape":shape,"status":report.get("status",proc["status"]),"report":str(p),"sha256":digest(p) if p.exists() else None})
                save(root/"results.json",{"protocol_sha256":digest(root/"protocol.json"),"rows":rows})
                print(rows[-1],flush=True)
                if not report.get("valid") or not all(report["valid"].values()) or report.get("status")=="failed":return


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("--freeze",action="store_true")
    p.add_argument("--worker",action="store_true");p.add_argument("--shape",nargs=3,type=int);p.add_argument("--phase")
    args=p.parse_args();root=args.root.resolve()
    if args.freeze:print(json.dumps(freeze(root)))
    elif args.worker:
        import torch
        with torch.inference_mode():worker(root,args.shape,args.phase)
    else:run(root)
