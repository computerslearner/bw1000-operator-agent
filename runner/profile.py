"""Capture and normalize hipprof activity for approved weekly evaluations."""
import argparse
import ctypes
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from runner.observation import (check_observed_call, evaluation_report, observation_task,
                                saved_inputs, snapshot_source, verify_runtime)
from runner.contract import ROOT, hash_files, positive_integer, report_run_id
from runner.environment import child_environment, device_snapshot
from runner.process import run_command


def save(path, data):
    temporary=path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_selection(baseline, shape_id, implementation, repeats):
    positive_integer(repeats,"repeats")
    if baseline.get("task_key") is not None:
        if repeats > 100 or implementation not in ("reference", "candidate"):
            raise ValueError("invalid Profile implementation or repeat count")
        _, rows = observation_task(baseline)
        for row in rows:
            if row["shape_id"] == shape_id:
                return row
        raise ValueError("requested Profile shape is absent from the approved evaluation")

    if repeats>100 or shape_id not in ("R05","R06","R07") or implementation not in ("reference","candidate"):
        raise ValueError("only R05/R06/R07 reference/candidate captures of at most 100 calls are supported")
    if (baseline.get("task_id"),baseline.get("numeric_profile"),baseline.get("spec_version")) != (
            "OP02","F32-v1","weekly-v2.0"):
        raise ValueError("an OP02/F32-v1 weekly-v2.0 baseline is required")
    if baseline.get("status") not in ("provisional_pass","passed") or baseline.get("correctness",{}).get("status") not in ("provisional_pass","passed"):
        raise ValueError("the baseline must have passed its diagnostic correctness gate")
    record=baseline["inputs"]["cases"][shape_id+"-uniform-s2026"]
    expected={"R05":(1,4097),"R06":(128,4097),"R07":(4,16384)}[shape_id]
    if (record["M"],record["N"],record["seed"]) != (*expected,2026):
        raise ValueError("saved case differs from the selected weekly shape")
    return record


class TraceControl:
    def __init__(self):
        self.tracer=ctypes.CDLL("/opt/dtk/lib/libroctracer64.so")
        self.markers=ctypes.CDLL("/opt/dtk/lib/libroctx64.so")
        for name in ("roctracer_start","roctracer_stop"):
            getattr(self.tracer,name).argtypes=[]
            getattr(self.tracer,name).restype=None
        self.markers.roctxRangePushA.argtypes=[ctypes.c_char_p]
        self.markers.roctxRangePushA.restype=ctypes.c_int
        self.markers.roctxRangePop.argtypes=[]
        self.markers.roctxRangePop.restype=ctypes.c_int

    def start(self,label):
        self.tracer.roctracer_start()
        if self.markers.roctxRangePushA(label.encode())<0:
            self.tracer.roctracer_stop()
            raise RuntimeError("failed to start the named trace range")

    def stop(self):
        try:
            if self.markers.roctxRangePop()<0:
                raise RuntimeError("trace range stack mismatch")
        finally:
            self.tracer.roctracer_stop()


def trace_calls(function,repeats,control,label,*,synchronize,clock_ns=time.perf_counter_ns):
    synchronize()
    control.start(label)
    try:
        start=clock_ns()
        for _ in range(repeats):
            function()
        synchronize()
        elapsed=(clock_ns()-start)/1000
    finally:
        control.stop()
    return {"calls":repeats,"instrumented_wall_us":elapsed,"normal_benchmark":False,
            "meaning":"diagnostic window under profiler instrumentation, not a performance sample"}


def profile_command(directory,request_path,counter_probe=False):
    if type(counter_probe) is not bool:
        raise ValueError("counter probe must be an explicit boolean")
    return ["/opt/dtk/bin/hipprof",*(["--pmc"] if counter_probe else []),
            "--hip-trace","--hiptx-trace","--trace-args","--trace-off",
            "-d",str(directory/"temp"),"-o",str(directory/"trace"),
            sys.executable,"-m","runner.profile","--worker-request",str(request_path)]


def capture(baseline_path,shape_id,implementation,*,repeats=20,run_id=None,timeout_seconds=240,pass_fds=(),counter_probe=False):
    baseline_path, baseline, baseline_sha256 = evaluation_report(baseline_path)
    record = validate_selection(baseline, shape_id, implementation, repeats)
    task, _ = observation_task(baseline)
    now=datetime.now(ZoneInfo("Asia/Shanghai"))
    run_id=report_run_id(run_id)
    directory=ROOT/"reports/profiles"/run_id
    directory.mkdir(parents=True)
    temporary=directory/"temp"
    temporary.mkdir()
    request={"baseline_report":str(baseline_path),"baseline_sha256":baseline_sha256,
             "shape_id":shape_id,"implementation":implementation,"repeats":repeats,
             "range_label":"HLK_"+task.task_id+"_"+shape_id+"_"+implementation,
             "profile_source_sha256":digest(__file__)}
    request_path=directory/"request.json"
    save(request_path,request)
    command=profile_command(directory,request_path,counter_probe)
    metadata={"run_id":run_id,"created_at":now.isoformat(),"task_id":task.task_id,"task_key":task.key,"numeric_profile":baseline["numeric_profile"],
              "spec_version":baseline["spec_version"],**request,"shape":[record[axis] for axis in task.dimensions],
              "command":command,"device_before":device_snapshot(),"status":"running",
              "analysis":{"status":"not_run"},"formal_performance_eligible":False,
              "normal_benchmark":False,"hardware_counters":{"status":"not_collected",
                "bandwidth":None,"occupancy":None,"compute_memory_time_split":None,
                "reason":"this invocation collects API/activity trace, not hardware counters"}}
    save(directory/"metadata.json",metadata)
    process=run_command(command,directory/"capture.log",timeout_seconds=timeout_seconds,pass_fds=pass_fds,
                        output_limit_bytes=8*1024*1024,env=child_environment())
    worker_path=directory/"worker_result.json"
    worker=json.loads(worker_path.read_text()) if worker_path.exists() else {"status":"missing_worker_report"}
    metadata.update(process=process,worker=worker,device_after=device_snapshot())
    metadata["status"]=("captured" if process["returncode"]==0 and worker["status"]=="captured"
                         and (directory/"trace.json").exists() else "capture_failed")
    metadata["artifacts"]={p.name:digest(p) for p in directory.glob("trace*") if p.is_file()}
    if counter_probe:
        metadata["counter_probe"]={"enabled":True,"scope":"PMC may include warmup; candidate attribution and units require validation",
            "artifacts":{str(p.relative_to(directory)):digest(p) for p in directory.rglob("*")
                         if p.is_file() and p.suffix==".csv"},"validated_fields":None}
    save(directory/"metadata.json",metadata)
    return metadata,directory


def run_worker(request_path):
    import torch
    from runner.compiler import build_shapes
    from runner.device import verify_assigned_device
    from runner.weekly import make_timed_calls

    request_path=Path(request_path).resolve()
    if not request_path.is_relative_to(ROOT/"reports/profiles"):
        raise ValueError("profile request must be inside reports/profiles")
    directory=request_path.parent
    request=json.loads(request_path.read_text())
    result={"status":"running","normal_benchmark":False}
    result_path=directory/"worker_result.json"
    save(result_path,result)
    try:
        result["device"]=verify_assigned_device()
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        baseline_path, baseline, checksum = evaluation_report(request["baseline_report"])
        if checksum != request["baseline_sha256"]:
            raise ValueError("baseline report changed")
        record = validate_selection(baseline, request["shape_id"], request["implementation"], request["repeats"])
        task, _ = observation_task(baseline)
        runtime = verify_runtime(baseline, result["device"])
        sys.dont_write_bytecode = True
        source, source_root = snapshot_source(baseline_path, baseline, directory / "source_snapshot")
        inputs = saved_inputs(task, record)
        result.update(source_hash=baseline["source_hash"], task_hash=baseline["task_hash"],
                      input_sha256=record["input_sha256"], plan=baseline["plan"],
                      candidate_id=baseline["candidate_id"], environment_id=baseline["environment_id"],
                      runtime=runtime, runner_hash=hash_files(list((ROOT/"runner").glob("*.py"))))
        for key in ("source_candidate_id", "source_manifest_sha256"):
            if key in baseline:
                result[key] = baseline[key]
        with torch.inference_mode():
            kernels, builds = build_shapes(source, [task.shape_key(record)], baseline["plan"],
                                           directory / "generated", source_root=source_root)
            reference, candidate = make_timed_calls(task, kernels, record, inputs)
            correctness = check_observed_call(task, kernels, record, inputs, baseline["tolerance_record"])
            if correctness["status"]!="provisional_pass":
                raise RuntimeError("profile candidate did not pass correctness")
            for function in (reference,candidate):
                for _ in range(20):function()
            torch.cuda.synchronize()
            function=reference if request["implementation"]=="reference" else candidate
            result["diagnostic_window"]=trace_calls(function,request["repeats"],TraceControl(),
                         request["range_label"],synchronize=torch.cuda.synchronize)
        result.update(status="captured",correctness=correctness,compile=builds,
                      trace_control="roctracer_start/stop with named roctx range; hipprof starts trace-off")
        save(result_path,result)
        return 0
    except Exception as exc:
        import traceback
        traceback.print_exc()
        result.update(status="capture_failed",error=repr(exc))
        save(result_path,result)
        return 2


def parse_launch_arguments(arguments):
    import math
    import re
    fields={key:int(value) for key,value in re.findall(
        r"\b(gridDim[XYZ]|blockDim[XYZ]|sharedMemBytes)\s*=\s*(\d+)",arguments)}
    def dimensions(prefix,structure):
        names=[prefix+axis for axis in "XYZ"]
        if all(name in fields for name in names):
            return [fields[name] for name in names]
        match=re.search(r"\b"+structure+r"\s*=\s*\{([^}]+)\}",arguments)
        values=dict(re.findall(r"\b([xyz])\s*=\s*(\d+)",match.group(1))) if match else {}
        return [int(values[axis]) for axis in "xyz"] if all(axis in values for axis in "xyz") else None
    grid=dimensions("gridDim","numBlocks")
    block=dimensions("blockDim","dimBlocks")
    return {"grid_blocks":grid,"block_threads":block,
            "total_blocks":math.prod(grid) if grid else None,
            "threads_per_block":math.prod(block) if block else None,
            "dynamic_shared_bytes":fields.get("sharedMemBytes")}


def analyze_trace(document,metadata):
    from collections import Counter,defaultdict
    from runner.timing import weekly_summary
    worker=metadata.get("worker",{})
    calls=worker.get("diagnostic_window",{}).get("calls")
    if (metadata.get("status")!="captured" or "--trace-off" not in metadata.get("command",[]) or
            "roctracer_start/stop" not in worker.get("trace_control","") or
            type(calls) is not int or calls<1 or calls!=metadata.get("repeats")):
        raise ValueError("an explicitly gated successful capture with matching call count is required")
    events=document.get("traceEvents",[])
    tracks={str(e["pid"]):e.get("args",{}).get("name","") for e in events
            if e.get("ph")=="M" and e.get("name")=="process_name"}
    kernels=[e for e in events if e.get("ph")=="X" and
             "Compute on Device" in tracks.get(str(e.get("pid")),"")]
    apis=[e for e in events if e.get("ph")=="X" and e.get("args",{}).get("api_type")=="hip"]
    names=Counter(e["name"] for e in kernels)
    if not kernels or not apis or len(kernels) % calls:
        raise ValueError("missing activity or kernel count does not match the gated call count")
    if metadata["implementation"]=="reference" and "main_kernel" in names:
        raise ValueError("candidate warmup activity leaked into the reference trace")

    def interval(event):
        args=event.get("args",{})
        try:
            start,end=int(args["BeginNs"]),int(args["EndNs"])
        except (KeyError,ValueError,TypeError) as exc:
            raise ValueError("exact nanosecond trace fields are required") from exc
        if end<=start:
            raise ValueError("invalid trace interval")
        return start,end

    ordered = sorted(kernels, key=interval)
    width = len(ordered) // calls
    signature = [event["name"] for event in ordered[:width]]
    if [event["name"] for event in ordered] != signature * calls:
        raise ValueError("kernel activity has no stable repeated launch order")
    stages = []
    for index, name in enumerate(signature):
        stage_durations = [(end - start) / 1000 for start, end in
                           (interval(event) for event in ordered[index::width])]
        stages.append({"position": index, "kernel": name, "launches": len(stage_durations),
                       "timing": weekly_summary(stage_durations)})

    intervals=sorted(interval(e) for e in kernels)
    union=0
    left,right=intervals[0]
    for start,end in intervals[1:]:
        if start<=right:
            right=max(right,end)
        else:
            union+=right-left
            left,right=start,end
    union+=right-left
    span=max(end for _,end in intervals)-min(start for start,_ in intervals)
    durations=[(end-start)/1000 for start,end in intervals]
    api_stats=defaultdict(lambda:{"calls":0,"total_us":0.0})
    for event in apis:
        start,end=interval(event)
        stat=api_stats[event["name"]]
        stat["calls"]+=1
        stat["total_us"]+=(end-start)/1000
    configurations={}
    for event in kernels:
        config=parse_launch_arguments(event.get("args",{}).get("args",""))
        key=json.dumps({"kernel":event["name"],**config},sort_keys=True)
        if key not in configurations:
            configurations[key]={"kernel":event["name"],**config,"calls":0}
        configurations[key]["calls"]+=1
    all_intervals=intervals+[interval(e) for e in apis]
    trace_span=(max(end for _,end in all_intervals)-min(start for start,_ in all_intervals))/1000
    return {"feedback_schema":"hipprof-trace-v1","status":"analyzed","normal_benchmark":False,
            "profiled_calls":calls,"kernel_calls":len(kernels),"kernel_names":dict(names),
            "scope_selection":"gated trace with repeating kernel name order",
            "observed_launch_sequence":stages,
            "named_range_observed":any(metadata.get("range_label","") and
                                       metadata["range_label"] in str(e) for e in events),
            "kernel_timing":weekly_summary(durations),"kernel_sum_us":sum(durations),
            "kernel_active_union_us":union/1000,"kernel_span_us":span/1000,
            "inter_kernel_gap_us":(span-union)/1000,"observed_trace_span_us":trace_span,
            "hip_api_calls":len(apis),"hip_api_summed_us":sum(s["total_us"] for s in api_stats.values()),
            "hip_api_by_name":dict(sorted(api_stats.items(),key=lambda pair:-pair[1]["total_us"])),
            "launch_configurations":list(configurations.values()),
            "hardware_counters":{"status":"not_collected","memory_bandwidth":None,
                                 "occupancy":None,"vgpr_per_thread":None,"static_lds_bytes":None,
                                 "compute_memory_time_split":None},
            "limits":["Launch positions follow observed kernel start order across the gated window.",
                      "Trace durations include profiler perturbation and are not normal benchmark samples.",
                      "CPU API intervals can overlap GPU activity; their sums are not additive fractions.",
                      "Dynamic shared memory in launch arguments is not total LDS allocation.",
                      "Grid size alone does not prove the performance bottleneck."]}


def analyze_hcu_profile(directory):
    directory=Path(directory).resolve()
    if not directory.is_relative_to(ROOT/"reports/profiles"):
        raise ValueError("analysis input must be inside reports/profiles")
    path=directory/"metadata.json"
    metadata=json.loads(path.read_text())
    trace=directory/"trace.json"
    if digest(trace)!=metadata["artifacts"]["trace.json"]:
        raise ValueError("raw trace changed since capture")
    result=analyze_trace(json.loads(trace.read_text()),metadata)
    result.update(run_id=metadata["run_id"],shape_id=metadata["shape_id"],shape=metadata["shape"],
                  implementation=metadata["implementation"],baseline_report=metadata["baseline_report"],
                  baseline_sha256=metadata["baseline_sha256"],trace_sha256=digest(trace),
                  profile_source_sha256=metadata["profile_source_sha256"],
                  analysis_source_sha256=digest(__file__),
                  source_hash=metadata["worker"]["source_hash"],
                  input_sha256=metadata["worker"]["input_sha256"],
                  formal_performance_eligible=False)
    for key in ("candidate_id", "task_hash", "environment_id", "source_candidate_id", "source_manifest_sha256"):
        if key in metadata["worker"]:
            result[key] = metadata["worker"][key]
    if metadata.get("task_key"):
        result["task_key"] = metadata["task_key"]
        result["device_pci_bus_id"] = metadata["worker"]["device"]["pci_bus_id"]
    feedback = None
    analysis_path = directory / "analysis.json"
    if metadata.get("task_key") and metadata["implementation"] == "candidate":
        from agent.feedback import profile_facts
        _, evaluation, checksum = evaluation_report(metadata["baseline_report"])
        if checksum != metadata["baseline_sha256"]:
            raise ValueError("evaluation report changed since capture")
        # Validate and hash the same serialized bytes that are written by save().
        analysis_bytes = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
        feedback = profile_facts(result, evaluation, analysis_path, hashlib.sha256(analysis_bytes).hexdigest())
    save(analysis_path, result)
    metadata["analysis"]={"status":"analyzed","summary":str(analysis_path),
                          "sha256":digest(analysis_path)}
    if feedback is not None:
        evidence_path = directory / "feedback.json"
        save(evidence_path, feedback)
        metadata["analysis"]["feedback"] = {"path": str(evidence_path), "sha256": digest(evidence_path)}
    save(path,metadata)
    return result



def analyze_profile(directory):
    from optimization.registry import registered_extensions, resolve_task_component
    metadata=json.loads((Path(directory)/"metadata.json").read_text())
    key=metadata.get("task_key")
    handler=resolve_task_component(key,"profile_parser") if key in registered_extensions() else analyze_hcu_profile
    if handler is None:
        raise ValueError("task has no profile parser")
    if handler is analyze_profile:
        handler=analyze_hcu_profile
    return handler(directory)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyze",help="normalize an existing capture without running GPU work")
    parser.add_argument("--baseline-report")
    parser.add_argument("--run-id",help=argparse.SUPPRESS)
    parser.add_argument("--shape-id")
    parser.add_argument("--implementation",choices=("reference","candidate"))
    parser.add_argument("--counter-probe",action="store_true",help="collect isolated PMC diagnostic artifacts without assuming their meaning")
    parser.add_argument("--repeats",type=int,default=20)
    parser.add_argument("--worker-request",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker_request:
        return run_worker(args.worker_request)
    if args.analyze:
        result=analyze_profile(args.analyze)
        print(json.dumps({"status":result["status"],"analysis":str(Path(args.analyze)/"analysis.json")}))
        return 0
    if not all((args.baseline_report,args.shape_id,args.implementation)):
        parser.error("baseline-report, shape-id and implementation are required")
    try:
        data,path=capture(args.baseline_report,args.shape_id,args.implementation,repeats=args.repeats,run_id=args.run_id,counter_probe=args.counter_probe)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({"status":data["status"],"profile":str(path)},ensure_ascii=False))
    return 0 if data["status"]=="captured" else 2


if __name__=="__main__":
    raise SystemExit(main())
