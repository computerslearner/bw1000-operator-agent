"""Separate hipprof diagnostics for the saved OP02 baseline; never normal timing."""
import argparse
import ctypes
import hashlib
import json
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from runner.contract import ROOT, hash_files, positive_integer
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
    if repeats>100 or shape_id not in ("R05","R06") or implementation not in ("reference","candidate"):
        raise ValueError("only R05/R06 reference/candidate captures of at most 100 calls are supported")
    if (baseline.get("task_id"),baseline.get("numeric_profile"),baseline.get("spec_version")) != (
            "OP02","F32-v1","weekly-v2.0"):
        raise ValueError("an OP02/F32-v1 weekly-v2.0 baseline is required")
    if baseline.get("status") not in ("provisional_pass","passed") or baseline.get("correctness",{}).get("status") not in ("provisional_pass","passed"):
        raise ValueError("the baseline must have passed its diagnostic correctness gate")
    record=baseline["inputs"]["cases"][shape_id+"-uniform-s2026"]
    expected=(1,4097) if shape_id=="R05" else (128,4097)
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


def capture(baseline_path,shape_id,implementation,*,repeats=20):
    baseline_path=Path(baseline_path).resolve()
    if not baseline_path.is_relative_to(ROOT/"reports/evaluations") or not baseline_path.is_file():
        raise ValueError("baseline report must be inside reports/evaluations")
    baseline=json.loads(baseline_path.read_text())
    record=validate_selection(baseline,shape_id,implementation,repeats)
    now=datetime.now(ZoneInfo("Asia/Shanghai"))
    run_id=now.strftime("%Y%m%d_%H%M%S_%f")+"_"+uuid.uuid4().hex[:6]
    directory=ROOT/"reports/profiles"/run_id
    directory.mkdir(parents=True)
    temporary=directory/"temp"
    temporary.mkdir()
    request={"baseline_report":str(baseline_path),"baseline_sha256":digest(baseline_path),
             "shape_id":shape_id,"implementation":implementation,"repeats":repeats,
             "range_label":"HLK_OP02_"+shape_id+"_"+implementation,
             "profile_source_sha256":digest(__file__)}
    request_path=directory/"request.json"
    save(request_path,request)
    command=["/opt/dtk/bin/hipprof","--hip-trace","--hiptx-trace","--trace-args","--trace-off",
             "-d",str(temporary),"-o",str(directory/"trace"),
             sys.executable,"-m","runner.profile","--worker-request",str(request_path)]
    metadata={"run_id":run_id,"created_at":now.isoformat(),"task_id":"OP02","numeric_profile":"F32-v1",
              "spec_version":"weekly-v2.0",**request,"shape":[record["M"],record["N"]],
              "command":command,"device_before":device_snapshot(),"status":"running",
              "analysis":{"status":"not_run"},"formal_performance_eligible":False,
              "normal_benchmark":False,"hardware_counters":{"status":"not_collected",
                "bandwidth":None,"occupancy":None,"compute_memory_time_split":None,
                "reason":"this invocation collects API/activity trace, not hardware counters"}}
    save(directory/"metadata.json",metadata)
    process=run_command(command,directory/"capture.log",timeout_seconds=240,
                        output_limit_bytes=8*1024*1024,env=child_environment())
    worker_path=directory/"worker_result.json"
    worker=json.loads(worker_path.read_text()) if worker_path.exists() else {"status":"missing_worker_report"}
    metadata.update(process=process,worker=worker,device_after=device_snapshot())
    metadata["status"]=("captured" if process["returncode"]==0 and worker["status"]=="captured"
                         and (directory/"trace.json").exists() else "capture_failed")
    metadata["artifacts"]={p.name:digest(p) for p in directory.glob("trace*") if p.is_file()}
    save(directory/"metadata.json",metadata)
    return metadata,directory


def run_worker(request_path):
    import torch
    from runner.compiler import build_shapes
    from runner.device import verify_assigned_device
    from runner.weekly import check_call,make_timed_calls,tensor_hash
    from runner.weekly_op02 import TASK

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
        baseline_path=Path(request["baseline_report"])
        if digest(baseline_path)!=request["baseline_sha256"]:
            raise ValueError("baseline report changed")
        baseline=json.loads(baseline_path.read_text())
        record=validate_selection(baseline,request["shape_id"],request["implementation"],request["repeats"])
        if hash_files([p for p in TASK.directory.iterdir() if p.is_file()])!=baseline["task_hash"]:
            raise ValueError("task/reference/tolerance changed since the baseline")
        source=baseline_path.parent/"candidate.py"
        if digest(source)!=baseline["source_hash"]:
            raise ValueError("candidate snapshot changed")
        file=Path(record["file"]).resolve()
        if not file.is_relative_to(ROOT/"results/inputs") or digest(file)!=record["file_sha256"]:
            raise ValueError("saved input file changed")
        payload=torch.load(file,map_location="cpu",weights_only=True)
        x=payload["x"]
        if tensor_hash(x)!=record["input_sha256"]:
            raise ValueError("saved input values changed")
        x=x.to("cuda")
        result.update(source_hash=baseline["source_hash"],task_hash=baseline["task_hash"],
                      input_sha256=record["input_sha256"],plan=baseline["plan"],
                      runner_hash=hash_files(list((ROOT/"runner").glob("*.py"))))
        with torch.inference_mode():
            kernels,builds=build_shapes(source,[(record["M"],record["N"])],
                                         baseline["plan"],directory/"generated")
            reference,candidate=make_timed_calls(TASK,kernels,record,(x,))
            compiled=kernels[(record["M"],record["N"])]
            def checked_call(value):
                output=torch.empty((value.shape[0],1),device=value.device,dtype=torch.float32)
                compiled(value,output)
                return output
            tolerance=baseline["tolerance_record"]
            correctness=check_call(TASK,checked_call,(x,),atol=tolerance["atol"],rtol=tolerance["rtol"])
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-report")
    parser.add_argument("--shape-id",choices=("R05","R06"))
    parser.add_argument("--implementation",choices=("reference","candidate"))
    parser.add_argument("--repeats",type=int,default=20)
    parser.add_argument("--worker-request",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker_request:
        return run_worker(args.worker_request)
    if not all((args.baseline_report,args.shape_id,args.implementation)):
        parser.error("baseline-report, shape-id and implementation are required")
    try:
        data,path=capture(args.baseline_report,args.shape_id,args.implementation,repeats=args.repeats)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({"status":data["status"],"profile":str(path)},ensure_ascii=False))
    return 0 if data["status"]=="captured" else 2


if __name__=="__main__":
    raise SystemExit(main())
