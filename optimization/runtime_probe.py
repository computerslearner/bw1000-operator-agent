"""Run a bounded model graph in the device-only container and measure complete calls."""
import argparse
import json
from pathlib import Path


def validate_request(request):
    import math
    from optimization.model_graph import ModelGraph
    expected={"graph","catalogs","inputs","paths","reference_path","seed","atol","rtol"}
    if not isinstance(request,dict) or set(request)!=expected:raise ValueError("invalid graph probe fields")
    graph=ModelGraph(request["graph"],{key:None for key in request["catalogs"]})
    if set(request["inputs"])!=set(request["graph"]["inputs"]):raise ValueError("probe graph input mismatch")
    total=0
    for spec in request["inputs"].values():
        if set(spec)!={"shape","dtype"} or spec["dtype"] not in ("float16","float32") or not 1<=len(spec["shape"])<=4:
            raise ValueError("invalid probe tensor")
        if any(type(n) is not int or not 1<=n<=2048 for n in spec["shape"]):raise ValueError("probe tensor extent exceeds bounds")
        total+=math.prod(spec["shape"])*(2 if spec["dtype"]=="float16" else 4)
    if total>128*1024**2:raise ValueError("probe input storage exceeds bounds")
    if type(request["seed"]) is not int or not 0<=request["seed"]<2**31:raise ValueError("invalid probe seed")
    if not request["paths"] or request["reference_path"] not in request["paths"]:raise ValueError("missing reference path")
    for mask in request["paths"].values():
        if not isinstance(mask,list) or not set(mask)<=graph.node_ids:raise ValueError("unknown graph substitution node")
    if any(type(request[k]) not in (float,int) or not math.isfinite(request[k]) or request[k]<0 for k in ("atol","rtol")):
        raise ValueError("invalid graph correctness tolerance")


def worker(request_path):
    import csv
    import time
    import torch
    from optimization.model_graph import ModelGraph
    from optimization.runtime_dispatch import BoundOperator
    from runner.device import verify_assigned_device
    from runner.process import save
    from runner.timing import benchmark_weekly_pair
    from runner.weekly import tensor_hash
    request=json.loads(request_path.read_bytes());validate_request(request);torch.set_num_threads(1)
    torch.manual_seed(request["seed"])
    values={}
    for name,spec in request["inputs"].items():
        if spec["dtype"] not in ("float16","float32") or not spec["shape"] or any(type(n) is not int or not 1<=n<=2048 for n in spec["shape"]):
            raise ValueError("invalid runtime probe tensor")
        values[name]=(torch.rand(spec["shape"],dtype=torch.float32)-0.5).to(dtype=getattr(torch,spec["dtype"]),device="cuda")
    operators={name:BoundOperator(Path(ref["path"])) for name,ref in request["catalogs"].items()}
    graph=ModelGraph(request["graph"],operators)
    before=tensor_hash(*values.values())
    expected=graph(values,reference_nodes=graph.node_ids)
    report={"status":"running","device":verify_assigned_device(),"correctness":{},"timing":{},"cold_load_seconds":{},
            "allocator":{},"formal_performance_eligible":False,"input_sha256":before,"dispatch_in_timed_call":True}
    calls={}
    for label,mask in request["paths"].items():
        def invoke(mask=mask):return graph(values,reference_nodes=mask)
        started=time.perf_counter();observed=invoke();torch.cuda.synchronize()
        report["cold_load_seconds"][label]=time.perf_counter()-started
        passed=all(torch.isfinite(observed[k]).all().item() and torch.allclose(
            observed[k].float(),expected[k].float(),atol=request["atol"],rtol=request["rtol"]) for k in expected)
        report["correctness"][label]={"passed":passed,"max_abs_error":max((observed[k].float()-expected[k].float()).abs().max().item() for k in expected)}
        if not passed:raise ValueError("runtime graph correctness failed")
        calls[label]=invoke
    if tensor_hash(*values.values())!=before:raise ValueError("runtime graph changed an input")
    root=Path("/runtime-output")
    with (root/"raw_timing.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames="path implementation metric round_id sample_id inner_repeats elapsed_us group_total_us".split())
        writer.writeheader()
        for label,invoke in calls.items():
            torch.cuda.synchronize();base=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
            output=invoke();torch.cuda.synchronize()
            report["allocator"][label]={"peak_additional_bytes":torch.cuda.max_memory_allocated()-base,
                                       "live_with_output_bytes":torch.cuda.memory_allocated()-base}
            del output
            measured=benchmark_weekly_pair(calls[request["reference_path"]],invoke)
            writer.writerows({"path":label,**row} for row in measured["samples"])
            report["timing"][label]={k:v for k,v in measured.items() if k!="samples"}
    report.update(status="diagnostic_measured",runtime={k:v.stats for k,v in operators.items()})
    save(root/"report.json",report)
    print("RUNTIME_GRAPH_RESULT="+json.dumps({"status":report["status"],"input_sha256":before}))


def probe(request, work):
    from agent.source_scoring import bound, receipt
    from optimization.device_worker import container, run_container
    from optimization.jobs import device_slot
    from runner.contract import ROOT
    from runner.process import save
    validate_request(request)
    work=Path(work).resolve();work.mkdir(parents=True,exist_ok=True)
    request_path=work/"request.json";target=work/"result.json"
    if request_path.exists() and json.loads(request_path.read_bytes())!=request:raise ValueError("runtime probe identity changed")
    if target.exists():
        result=json.loads(target.read_bytes());bound(result["report"]);bound(result["samples"]);return result
    if (work/"intent.json").exists():raise RuntimeError("runtime probe dispatch is unresolved")
    save(request_path,request)
    output=work/"output";output.mkdir(exist_ok=True)
    command,bind=container(work,memory="4g");command+=["--cpuset-cpus","16"]
    bind(ROOT/"agent",ROOT/"agent");bind(ROOT/"tasks",ROOT/"tasks")
    bind(request_path,"/runtime-request.json");bind(output,"/runtime-output",readonly=False)
    refs={}
    for item in request["catalogs"].values():
        path=bound(item).resolve();refs[str(path)]=path
        catalog=json.loads(path.read_bytes())
        for entry in catalog["entries"]:
            for key in ("package","evaluation","specialization_validation"):
                if key in entry:
                    path=bound(entry[key]).resolve();refs[str(path)]=path
    for path in refs.values():bind(path,path)
    save(work/"intent.json",{"request":receipt(request_path)})
    with device_slot(wait_seconds=900) as slot:
        log=run_container(work,command,["-m","optimization.runtime_probe","--worker","/runtime-request.json"],240,slot)
    if not any(line.startswith("RUNTIME_GRAPH_RESULT=") for line in log.read_text().splitlines()):
        raise RuntimeError("runtime graph worker did not publish a completion receipt")
    value={"status":"diagnostic_measured","request":receipt(request_path),"report":receipt(output/"report.json"),
           "samples":receipt(output/"raw_timing.csv"),"process":receipt(work/"process.json"),"formal_performance_eligible":False}
    save(target,value);return value


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("--worker",type=Path)
    cli.add_argument("--request",type=Path);cli.add_argument("--directory",type=Path);args=cli.parse_args()
    if args.worker:worker(args.worker)
    else:print(json.dumps(probe(json.loads(args.request.read_bytes()),args.directory)))
