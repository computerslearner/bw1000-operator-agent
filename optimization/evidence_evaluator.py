"""Trusted finite-source evaluation shared by fresh device search and matched Agent runs."""
import hashlib,json,math,os,time
from pathlib import Path
from runner.contract import ROOT
from runner.observation import digest
from runner.process import save


def load(path):return json.loads(Path(path).read_bytes())


def verify(root):
    spec=load(root/"protocol.json")
    for name,checksum in spec["source_hashes"].items():
        if digest(ROOT/name)!=checksum:raise ValueError("frozen source changed: "+name)
    return spec


def admit(root,directory):
    import subprocess,sys
    from runner.device_pool import MASKS,scan,choose
    spec=verify(root)
    env={k:v for k,v in os.environ.items() if k not in MASKS}
    devices=json.loads(subprocess.check_output([sys.executable,"-m","runner.device_pool","--enumerate"],env=env,text=True,cwd=ROOT))
    samples=scan(devices,samples=5)
    choose([x if x["pci_bus_id"]==spec["pci"] else {**x,"samples":[]} for x in samples],min_free_bytes=8*2**30,max_busy=10)
    save(directory/"device-admission.json",{"observations":samples,"required_pci":spec["pci"],"policy":{"min_free_bytes":8*2**30,"max_busy":10},"exclusive":False})


class Evaluator:
    def __init__(self,root,task,work):
        import torch
        from runner.device import verify_assigned_device
        from runner.task_registry import get_task_adapter
        from runner.weekly import tensor_hash
        from runner.workload_protocol import resource_preflight
        self.root,self.task,self.work=Path(root),task,Path(work)
        self.spec=verify(root);self.data=self.spec["tasks"][task];self.adapter=get_task_adapter(task);self.contract=self.adapter.task
        self.work.mkdir(parents=True,exist_ok=True)
        os.sched_setaffinity(0,[16]);torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        self.device=verify_assigned_device()
        if self.device["pci_bus_id"]!=self.spec["pci"]:raise ValueError("evaluation moved physical PCI")
        self.cpu={};self.inputs={};self.hashes={};self.built={};self.records={}
        for shape in self.data["shapes"]:
            key=tuple(shape);row=dict(zip(self.contract.dimensions,shape))
            preflight=resource_preflight(task,shape,free_bytes=torch.cuda.mem_get_info()[0])
            if not preflight["admitted"]:raise ValueError("resource admission failed")
            self.cpu[key]={};self.inputs[key]={};self.hashes[key]={}
            for pattern,seed in [("uniform",17),("uniform",29),("uniform",2026),("zeros",0),("tail_probe",0)]:
                values=self.contract.reference.make_inputs({**row,"pattern":pattern,"seed":seed})
                self.cpu[key][pattern,seed]=values;self.inputs[key][pattern,seed]=tuple(v.to("cuda") for v in values)
                self.hashes[key][pattern+str(seed)]=tensor_hash(*values)
        save(self.work/"input-manifest.json",{"task":task,"device":self.device,"hashes":{"x".join(map(str,k)):v for k,v in self.hashes.items()},"generator":"frozen task make_inputs, exact pattern+seed","source_sha256":digest(self.contract.directory/"reference.py")})

    def function(self,key,shape):
        from runner.workload_measure import build_trusted,candidate_call
        from runner.compiler import load_candidate
        cache=key,tuple(shape)
        if cache in self.built:return self.built[cache]
        item=next(c for c in self.data["candidates"] if c["id"]==key);source=ROOT/self.data["source"]
        module=load_candidate(source);work=self.work/"compiled"/key/"x".join(map(str,shape));work.mkdir(parents=True,exist_ok=True)
        if item["plan"]["strategy"]=="split":fn=module.parent;records=[];(work/"source.py").write_bytes(source.read_bytes())
        else:
            kernel,records=build_trusted(source,shape,item["plan"],work)
            values=self.inputs[tuple(shape)]["uniform",2026]
            fn=kernel.return_tensor if item["plan"]["strategy"]=="late" else candidate_call(self.contract,kernel,values)
        self.built[cache]=fn;self.records[cache]=records
        return fn

    def evaluate(self,key,target):
        import torch
        from runner.weekly import check_call,check_lifecycle
        from runner.workload_measure import normal_pair,residual_witness,gemm_witness,allocation
        from runner.workload_protocol import noise_gate
        from runner.environment import pci_load_window
        target=Path(target);target.mkdir(parents=True,exist_ok=True);path=target/"observation.json"
        if path.exists():raise ValueError("candidate observation already exists")
        result={"task":self.task,"candidate_id":key,"device":self.device,"protocol_sha256":digest(self.root/"protocol.json"),"compile":"not_run","correctness":False,"qualified":False,"shapes":[],"status":"started","load_before":pci_load_window(self.spec["pci"],samples=3)}
        save(path,result);started=time.perf_counter();compile_start=time.perf_counter();initial=self.data["initial_id"]
        try:
            with torch.inference_mode():
                for shape in self.data["shapes"]:
                    self.function(initial,shape);self.function(key,shape)
                result["compile"]="passed";result["compile_wall_seconds"]=time.perf_counter()-compile_start
                for shape in self.data["shapes"]:
                    skey=tuple(shape);functions={"contract":self.contract.reference.reference,"initial":self.function(initial,shape),"candidate":self.function(key,shape)}
                    checks=[]
                    for (pattern,seed),values in self.inputs[skey].items():
                        for arm,fn in functions.items():
                            checks.append({"arm":arm,"pattern":pattern,"seed":seed,**check_call(self.contract,fn,values,atol=self.contract.atol,rtol=self.contract.rtol)})
                            if seed==2026:checks.append({"arm":arm,"lifecycle":True,**check_lifecycle(self.contract,fn,values,atol=self.contract.atol,rtol=self.contract.rtol)})
                    witness=(residual_witness if self.task.startswith("residual") else gemm_witness)(shape,functions,self.contract.reference.reference)
                    exact=all(v["exact_pass"] for v in witness["implementations"].values()) if self.task.startswith("residual") else all(v["exact_pass"] for w in witness.values() for v in w["implementations"].values())
                    valid=exact and all(c["status"]=="provisional_pass" for c in checks)
                    row={"shape":shape,"checks":checks,"rounding":witness,"valid":valid,"builds":self.records[key,skey]}
                    if valid:
                        values=self.inputs[skey]["uniform",2026];base=lambda:functions["initial"](*values);call=lambda:functions["candidate"](*values);windows=[]
                        for index in range(2):
                            controls=[normal_pair(base,base) for _ in range(2)];windows.append({"index":index,"controls":controls,"gate":noise_gate(controls)})
                            if windows[-1]["gate"]["passed"]:break
                        row.update(windows=windows,timing=normal_pair(base,call),allocation=allocation(call))
                        row["qualified"]=windows[-1]["gate"]["passed"] and row["timing"]["stable"]
                    result["shapes"].append(row);save(path,result)
                result["correctness"]=all(x["valid"] for x in result["shapes"])
                result["qualified"]=result["correctness"] and all(x.get("qualified",False) for x in result["shapes"])
                result["latencies_us"]={str(x["shape"][0]):x["timing"]["candidate"]["median_us"] for x in result["shapes"] if x.get("qualified")}
                result["wall_geomean_us"]=math.exp(sum(math.log(v) for v in result["latencies_us"].values())/len(result["latencies_us"])) if result["qualified"] else None
                result["status"]="measured_development" if result["qualified"] else "diagnostic_unqualified" if result["correctness"] else "correctness_failed"
        except Exception as error:
            result.update(status="failed",error=type(error).__name__+": "+str(error))
            if result["compile"]!="passed":result["compile"]="failed"
        result["seconds"]=time.perf_counter()-started;result["load_after"]=pci_load_window(self.spec["pci"],samples=3)
        result["source_plan"]=next(x["plan"] for x in self.data["candidates"] if x["id"]==key)
        save(path,result)
        return result,path


def view(observation,path):
    return {"candidate_id":observation["candidate_id"],"compile":observation["compile"],"correctness":observation["correctness"],"qualified":observation["qualified"],"latencies_us":observation.get("latencies_us",{}),"report_sha256":digest(path)}
