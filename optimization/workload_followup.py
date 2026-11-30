"""Evaluator-only T32 interpolation and actual four-path FFN full calls."""
import argparse,json,math,os,sys,time,traceback
from pathlib import Path
from runner.contract import ROOT
from runner.observation import digest
from runner.process import save,run_command
BASE=ROOT/"results/engineering/bw1000_workloads/trace_lifecycle01"


def load(p):return json.loads(Path(p).read_bytes())


def selected(root):
 spec=load(root/"protocol.json");rows=load(root/"agent-results.json")["rows"]
 if len(rows)!=12:raise ValueError("Agent matrix must finish before evaluation")
 result={}
 for task,data in spec["tasks"].items():
  candidates=[r["best_for_confirmation"] for r in rows if r["task"]==task and r.get("best_for_confirmation")]
  chosen=min(candidates,key=lambda h:math.exp(sum(math.log(v) for v in h["latencies_us"].values())/2))
  union=sorted({h["candidate_id"] for h in candidates}|{data["initial_id"]})
  result[task]={"fragment":chosen["candidate_id"],"unseen":union}
 return result


def build(root,task,key,shape,values,work):
 from runner.compiler import load_candidate
 from runner.task_registry import get_task_adapter
 from runner.workload_measure import build_trusted,candidate_call
 spec=load(root/"protocol.json");data=spec["tasks"][task];item=next(c for c in data["candidates"] if c["id"]==key)
 source=ROOT/data["source"]
 if digest(source)!=item["source_sha256"]:raise ValueError("candidate source changed")
 module=load_candidate(source)
 if item["plan"]["strategy"]=="split":return module.parent,[]
 kernel,records=build_trusted(source,shape,item["plan"],work)
 return (kernel.return_tensor if item["plan"]["strategy"]=="late" else candidate_call(get_task_adapter(task).task,kernel,values)),records


def measured(base,call):
 from runner.workload_measure import normal_pair,allocation
 from runner.workload_protocol import noise_gate
 windows=[]
 for turn in range(2):
  controls=[normal_pair(base,base) for _ in range(2)];windows.append({"controls":controls,"gate":noise_gate(controls)})
  if windows[-1]["gate"]["passed"]:break
 return {"windows":windows,"timing":normal_pair(base,call),"allocation":allocation(call)}


def worker(root,kind,index):
 import torch
 from runner.device import verify_assigned_device
 from runner.environment import pci_load_window
 from runner.task_registry import get_task_adapter
 from runner.compiler import load_candidate
 from runner.weekly import check_call,check_lifecycle,tensor_hash
 from runner.workload_measure import residual_witness,gemm_witness
 from optimization.fusion_library_check import vendor_rms_fp32
 spec=load(root/"protocol.json");options=selected(root);reg=load(root/"evaluator-followup-registration.json")
 os.sched_setaffinity(0,[16]);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 out=root/"followup"/kind/str(index);out.mkdir(parents=True,exist_ok=True);target=out/"report.json"
 if target.exists():raise ValueError("observation exists")
 device=verify_assigned_device()
 if device["pci_bus_id"]!=spec["pci"]:raise ValueError("PCI changed")
 result={"kind":kind,"index":index,"device":device,"choices":options,"shapes":[],"status":"started","load_before":pci_load_window(spec["pci"],samples=5),"promotion":False}
 save(target,result)
 with torch.inference_mode():
  if kind=="unseen":
   for task,shape in reg["unseen"]["tasks"].items():
    contract=get_task_adapter(task).task;row=dict(zip(contract.dimensions,shape));functions={};records={}
    cpu=contract.reference.make_inputs({**row,"pattern":"uniform","seed":2026});values=tuple(v.to("cuda") for v in cpu)
    work=out/task;work.mkdir(exist_ok=True);torch.save(dict(zip(contract.input_names,cpu)),work/"timing-input.pt")
    for key in options[task]["unseen"]:functions[key],records[key]=build(root,task,key,shape,values,work/key)
    checks=[]
    for pattern,seed in [("uniform",17),("uniform",29),("uniform",2026),("zeros",0),("tail_probe",0)]:
     x=tuple(v.to("cuda") for v in contract.reference.make_inputs({**row,"pattern":pattern,"seed":seed}))
     for key,fn in functions.items():
      checks.append({"candidate":key,"pattern":pattern,"seed":seed,**check_call(contract,fn,x,atol=contract.atol,rtol=contract.rtol)})
      if seed==2026:checks.append({"candidate":key,"lifecycle":True,**check_lifecycle(contract,fn,x,atol=contract.atol,rtol=contract.rtol)})
    witness=(residual_witness if task.startswith("residual") else gemm_witness)(shape,functions,contract.reference.reference)
    exact=all(x["exact_pass"] for x in witness["implementations"].values()) if task.startswith("residual") else all(x["exact_pass"] for w in witness.values() for x in w["implementations"].values())
    valid=all(c["status"]=="provisional_pass" for c in checks) and exact
    initial=spec["tasks"][task]["initial_id"];timings={}
    if valid:
     baseline=lambda:functions[initial](*values)
     for key,fn in functions.items():timings[key]=measured(baseline,lambda f=fn:f(*values))
    result["shapes"].append({"task":task,"shape":shape,"checks":checks,"rounding":witness,"valid":valid,"builds":records,"timings":timings,"input_sha256":tensor_hash(*cpu)})
    save(target,result)
  else:
   front="matmul_bias_silu_v1";back="residual_rmsnorm_v1";m,n,k=reg["fragment"]["shape_M_N_K"]
   ft=get_task_adapter(front).task;bt=get_task_adapter(back).task
   cpu=ft.reference.make_inputs({"M":m,"N":n,"K":k,"pattern":"uniform","seed":2026});aux=bt.reference.make_inputs({"M":m,"N":n,"pattern":"uniform","seed":2026})
   values=tuple(x.to("cuda") for x in (*cpu,aux[1],aux[2]));torch.save(values_to_cpu(values),out/"timing-input.pt")
   fkey=options[front]["fragment"];bkey=options[back]["fragment"]
   fnew,fb=build(root,front,fkey,[m,n,k],values[:3],out/"front");bnew,bb=build(root,back,bkey,[m,n],(torch.empty((m,n),device="cuda",dtype=torch.float16),values[3],values[4]),out/"back")
   fparent=load_candidate(ROOT/spec["tasks"][front]["source"]).parent;bparent=vendor_rms_fp32
   def graph(f,b):return lambda x,w,bias,r,g:b(f(x,w,bias),r,g)
   functions={"parent_parent":graph(fparent,bparent),"selected_front_parent_back":graph(fnew,bparent),"parent_front_selected_back":graph(fparent,bnew),"selected_front_selected_back":graph(fnew,bnew)}
   reference=graph(ft.reference.reference,bt.reference.reference);checks=[]
   for pattern,seed in [("uniform",17),("uniform",29),("uniform",2026),("zeros",0),("tail_probe",0)]:
    a=ft.reference.make_inputs({"M":m,"N":n,"K":k,"pattern":pattern,"seed":seed});b=bt.reference.make_inputs({"M":m,"N":n,"pattern":pattern,"seed":seed});x=tuple(v.to("cuda") for v in (*a,b[1],b[2]));expected=reference(*x)
    for name,fn in functions.items():
     saved=[v.clone() for v in x];actual=fn(*x);torch.cuda.synchronize()
     good=bool(torch.allclose(actual,expected,atol=bt.atol,rtol=bt.rtol)) and all(torch.equal(u,v) for u,v in zip(x,saved))
     checks.append({"path":name,"pattern":pattern,"seed":seed,"passed":good,"max_abs_error":float((actual.float()-expected.float()).abs().max().item())})
     if seed==2026:
      first=fn(*x);copy=first.clone();changed=tuple(v.clone() for v in x);changed[0].mul_(.5);second=fn(*changed);torch.cuda.synchronize()
      checks.append({"path":name,"lifecycle":True,"passed":bool(torch.equal(first,copy) and torch.allclose(second,reference(*changed),atol=bt.atol,rtol=bt.rtol))})
   fw=gemm_witness([m,n,k],{"parent":fparent,"selected":fnew},ft.reference.reference)
   bw=residual_witness([m,n],{"parent":bparent,"selected":bnew},bt.reference.reference)
   valid=all(c["passed"] for c in checks) and all(x["exact_pass"] for w in fw.values() for x in w["implementations"].values()) and all(x["exact_pass"] for x in bw["implementations"].values())
   timings={}
   if valid:
    baseline=lambda:functions["parent_parent"](*values)
    for name,fn in functions.items():timings[name]=measured(baseline,lambda f=fn:f(*values))
   result["shapes"].append({"shape_M_N_K":[m,n,k],"checks":checks,"valid":valid,"front_rounding":fw,"back_rounding":bw,"front_build":fb,"back_build":bb,"timings":timings,"input_sha256":tensor_hash(*values)})
  result["load_after"]=pci_load_window(spec["pci"],samples=5);result["status"]="completed";save(target,result)


def values_to_cpu(values):return {str(i):x.cpu() for i,x in enumerate(values)}


def run(root):
 from optimization.jobs import device_slot
 from runner.device_pool import binding_environment
 choices=selected(root);spec=load(root/"protocol.json");out=root/"followup";out.mkdir(exist_ok=True)
 if (out/"selection.json").exists():raise ValueError("followup dispatched already")
 save(out/"selection.json",{"choices":choices,"agent_results_sha256":digest(root/"agent-results.json"),"registration_sha256":digest(root/"evaluator-followup-registration.json"),"source_sha256":digest(Path(__file__)),"scope":"evaluator-held T32, revealed only after Agent decisions terminated"});(out/"workload_followup.py").write_bytes(Path(__file__).read_bytes())
 env=binding_environment(load(root/"device-selection.json")["selected"]);env.update(PYTHONPATH=str(ROOT),TILELANG_DISABLE_CACHE="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
 lock=ROOT/"results/source_optimization"/(".card-"+spec["pci"].replace(":","_")+".lock")
 with device_slot(lock,wait_seconds=900):
  from runner.device_pool import MASKS,scan,choose
  import subprocess
  inventory_env={k:v for k,v in os.environ.items() if k not in MASKS}
  devices=json.loads(subprocess.check_output([sys.executable,"-m","runner.device_pool","--enumerate"],env=inventory_env,text=True,cwd=ROOT))
  samples=scan(devices,samples=5)
  choose([x if x["pci_bus_id"]==spec["pci"] else {**x,"samples":[]} for x in samples],min_free_bytes=8*2**30,max_busy=10)
  save(out/"device-admission.json",{"observations":samples,"same_pci":spec["pci"],"min_free_bytes":8*2**30,"max_busy":10})
  for kind in ["unseen","fragment"]:
   for index in [1,2]:
    work=out/kind/str(index);work.mkdir(parents=True,exist_ok=True);save(work/"intent.json",{"kind":kind,"index":index,"unix":time.time()})
    command=[sys.executable,"-m","optimization.workload_followup",str(root),"--worker",kind,"--index",str(index)]
    proc=run_command(command,work/"process.log",timeout_seconds=420,output_limit_bytes=2**20,env=env);save(work/"process.json",{**proc,"command":command});print(kind,index,proc["status"],flush=True)


if __name__=="__main__":
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("--worker");p.add_argument("--index",type=int);a=p.parse_args()
 if a.worker:worker(a.root.resolve(),a.worker,a.index)
 else:run(a.root.resolve())
