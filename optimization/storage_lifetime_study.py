"""Validate output allocation order above the unchanged caller-output device ABI."""
import argparse,json,os,subprocess,sys,time,traceback
from pathlib import Path
from runner.contract import ROOT
from runner.observation import digest
from runner.process import save,run_command
from runner.workload_protocol import noise_gate,resource_preflight
TASK="matmul_bias_silu_v1"
SOURCE=ROOT/"kernels/hcu/matmul_epilogue_fp16.py"


def freeze(root):
    parent=ROOT/"results/engineering/bw1000_workloads/epilogue01"
    files=[SOURCE,Path(__file__),ROOT/"runner/workload_measure.py",ROOT/"runner/workload_protocol.py",ROOT/"tasks"/TASK/"reference.py",ROOT/"tasks"/TASK/"tolerance_record.json"]
    expected={}
    for m in (1,128):
        work=parent/"screen"/f"{m}x18944x3584"/"compiled"
        expected[str(m)]={"hip_sha256":digest(work/"stage0.hip"),"device_text_sha256":digest(work/"stage0.text.bin")}
    spec={"id":"bw1000-lifetime01","scope":"upper-layer full returning-Tensor call; formal build/caller-output ABI retained",
          "shapes_M_N_K":[[1,18944,3584],[128,18944,3584]],"phases":["screen","confirm1","confirm2"],
          "arms":["mature_parent","ABI_early_output","return_tensor_late_output"],
          "primary":"paired ABI_early_output versus return_tensor_late_output; both include common GEMM, conversions, allocation, dispatch and group synchronization",
          "same_gemm":"source.library_product in both arms","expected_device_code":expected,
          "parent_protocol_sha256":digest(parent/"protocol.json"),"source_hashes":{str(p.relative_to(ROOT)):digest(p) for p in files},
          "pci":json.loads((root/"device-selection.json").read_bytes())["selected"]["pci_bus_id"],
          "hardware_sha256":digest(root/"hardware/hardware.json"),"selection_sha256":digest(root/"device-selection.json"),
          "git":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
          "AA":{"controls_per_window":2,"maximum_windows":2,"max_drift":.1,"max_relative_iqr":.1,"minimum_gain":"max(3%,3*maximum_AA_drift)"},
          "sampling":"same normal_pair 9 balanced groups, shared repeats 3..50, 15 diagnostic singles",
          "inputs":{"seeds":[17,29,2026],"patterns":["uniform","zeros","tail_probe"],"lifecycle":True,"two_exact_rounding_witnesses":True},
          "maximum_attempts_per_phase_shape":1,"timeout_seconds":420,"promotion":False,"new_model_calls":0,
          "allocation":"reset allocator peak around complete call; synchronize before and after; same live inputs and allocator context for all arms"}
    if spec["pci"]!=json.loads((parent/"protocol.json").read_bytes())["pci"]:raise ValueError("lifetime control must stay on parent PCI")
    path=root/"protocol.json"
    if path.exists():
        prior=json.loads(path.read_bytes())
        if {k:v for k,v in prior.items() if k!="frozen_unix"}!=spec:raise ValueError("lifetime protocol changed")
        return prior
    spec["frozen_unix"]=time.time()
    for f in files:
        dest=root/"source"/f.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(f.read_bytes())
    save(path,spec);return spec


def worker(root,shape,phase):
    import torch
    from runner.compiler import load_candidate
    from runner.task_registry import get_task_adapter
    from runner.workload_measure import build_trusted,candidate_call,normal_pair,allocation,gemm_witness
    from runner.weekly import check_call,check_lifecycle,tensor_hash
    from runner.device import verify_assigned_device
    from runner.environment import pci_load_window
    spec=freeze(root);os.sched_setaffinity(0,[16]);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False;torch.backends.cuda.matmul.allow_tf32=False
    work=root/phase/f"{shape[0]}x18944x3584";work.mkdir(parents=True,exist_ok=True)
    target=work/"report.json"
    if target.exists():raise ValueError("observation already exists")
    result={"phase":phase,"shape":shape,"device":verify_assigned_device(),"protocol_sha256":digest(root/"protocol.json"),"checks":[],"inputs":[],"timings":{},"promotion":False,"status":"started"}
    save(target,result)
    try:
        if result["device"]["pci_bus_id"]!=spec["pci"]:raise ValueError("PCI changed")
        result["resource_preflight"]=resource_preflight(TASK,shape,free_bytes=torch.cuda.mem_get_info()[0])
        if not result["resource_preflight"]["admitted"]:raise ValueError("resource admission failed")
        result["load_before"]=pci_load_window(spec["pci"],samples=5)
        task=get_task_adapter(TASK).task;module=load_candidate(SOURCE)
        payload=torch.load(ROOT/f"results/engineering/bw1000_workloads/batch01/screen/{TASK}/{shape[0]}x18944x3584/timing-input.pt",weights_only=True)
        values=tuple(payload[name].to("cuda") for name in task.input_names)
        kernel,builds=build_trusted(SOURCE,shape,{"block":256,"threads":128},work/"compiled");result["builds"]=builds
        text=work/"compiled/stage0.text.bin"
        subprocess.run(["/opt/dtk/llvm/bin/llvm-objcopy","--dump-section=.text="+str(text),str(work/"compiled/stage0.hsaco")],check=True)
        actual={"hip_sha256":digest(work/"compiled/stage0.hip"),"device_text_sha256":digest(text)}
        result["code_identity"]={"expected":spec["expected_device_code"][str(shape[0])],"actual":actual,"equal":actual==spec["expected_device_code"][str(shape[0])]}
        if not result["code_identity"]["equal"]:raise ValueError("device code changed; allocation-only control is invalid")
        calls={"mature_parent":module.parent,"ABI_early_output":candidate_call(task,kernel,values),"return_tensor_late_output":kernel.return_tensor}
        row=dict(zip(task.dimensions,shape))
        for pattern,seed in [("uniform",17),("uniform",29),("uniform",2026),("zeros",0),("tail_probe",0)]:
            cpu=task.reference.make_inputs({**row,"pattern":pattern,"seed":seed});args=tuple(x.to("cuda") for x in cpu)
            result["inputs"].append({"pattern":pattern,"seed":seed,"sha256":tensor_hash(*cpu)})
            for name,fn in calls.items():
                result["checks"].append({"implementation":name,"pattern":pattern,"seed":seed,**check_call(task,fn,args,atol=task.atol,rtol=task.rtol)})
                if seed==2026:result["checks"].append({"implementation":name,"pattern":"lifecycle",**check_lifecycle(task,fn,args,atol=task.atol,rtol=task.rtol)})
            save(target,result)
        result["rounding"]=gemm_witness(shape,calls,task.reference.reference)
        result["valid"]={name:all(c["status"]=="provisional_pass" for c in result["checks"] if c["implementation"]==name) and all(w["implementations"][name]["exact_pass"] for w in result["rounding"].values()) for name in calls}
        if not all(result["valid"].values()):result["status"]="correctness_rejected";return
        timed={name:(lambda f=fn:f(*values)) for name,fn in calls.items()};base=timed["ABI_early_output"]
        windows=[]
        for index in range(2):
            controls=[normal_pair(base,base) for _ in range(2)];windows.append({"index":index,"controls":controls,"gate":noise_gate(controls)})
            if windows[-1]["gate"]["passed"]:break
        result["windows"]=windows
        result["allocations"]={name:[allocation(fn) for _ in range(3)] for name,fn in timed.items()}
        result["timings"]["early_vs_late"]=normal_pair(base,timed["return_tensor_late_output"])
        result["timings"]["parent_vs_early"]=normal_pair(timed["mature_parent"],base)
        result["timings"]["parent_vs_late"]=normal_pair(timed["mature_parent"],timed["return_tensor_late_output"])
        result["load_after"]=pci_load_window(spec["pci"],samples=5)
        result["status"]="measured_development" if windows[-1]["gate"]["passed"] else "diagnostic_unqualified"
    except Exception:
        result["status"]="failed";result["error"]=traceback.format_exc();raise
    finally:save(target,result)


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
                if (work/"intent.json").exists():raise ValueError("no blind retries")
                save(work/"intent.json",{"protocol_sha256":digest(root/"protocol.json"),"phase":phase,"shape":shape,"unix":time.time()})
                command=[sys.executable,"-m","optimization.storage_lifetime_study",str(root),"--worker","--phase",phase,"--shape",*map(str,shape)]
                env=binding_environment(selected);env.update(TILELANG_DISABLE_CACHE="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
                proc=run_command(command,work/"process.log",timeout_seconds=420,output_limit_bytes=2**20,env=env);save(work/"process.json",{**proc,"command":command})
                p=work/"report.json";report=json.loads(p.read_bytes()) if p.exists() else {}
                rows.append({"phase":phase,"shape":shape,"status":report.get("status",proc["status"]),"report":str(p),"sha256":digest(p) if p.exists() else None})
                save(root/"results.json",{"protocol_sha256":digest(root/"protocol.json"),"rows":rows});print(rows[-1],flush=True)
                if not report.get("valid") or not all(report["valid"].values()) or report.get("status")=="failed":return


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("--freeze",action="store_true");p.add_argument("--worker",action="store_true");p.add_argument("--shape",nargs=3,type=int);p.add_argument("--phase")
    args=p.parse_args();root=args.root.resolve()
    if args.freeze:print(json.dumps(freeze(root)))
    elif args.worker:
        import torch
        with torch.inference_mode():worker(root,args.shape,args.phase)
    else:run(root)
