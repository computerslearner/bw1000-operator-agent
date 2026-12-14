"""Bounded standalone PMC probe using only a validated exported device package."""
import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

from optimization.device_worker import container,run_container
from optimization.jobs import device_slot
from runner.contract import ROOT
from runner.device_package import PACKAGES
from runner.observation import digest
from runner.process import save


def worker(package_path,case_key,calls):
    import torch
    from runner.device_package import LaunchGraph
    from runner.device import verify_assigned_device
    torch.set_num_threads(1)
    package=json.loads(package_path.read_bytes())
    case=package["cases"][case_key]
    values=[torch.zeros(shape,device="cuda",dtype=getattr(torch,dtype)) for shape,dtype in case["io"]]
    graph=LaunchGraph(case["graph"],case["io"])
    for _ in range(calls):graph(*values)
    torch.cuda.synchronize()
    print("PMC_WORKER_RESULT="+json.dumps({"candidate_package_sha256":digest(package_path),"case":case_key,
                      "calls":calls,"device":verify_assigned_device(),"normal_benchmark":False}))


def worker_result(text,expected_package,expected_case):
    rows=[line.split("=",1)[1] for line in text.splitlines() if line.startswith("PMC_WORKER_RESULT=")]
    if len(rows)!=1:return None
    try:data=json.loads(rows[0])
    except ValueError:return None
    if data.get("candidate_package_sha256")!=expected_package or data.get("case")!=expected_case or data.get("calls")!=20:
        return None
    return data


def probe(baseline_path,folder,*,case=None,mode="pmc"):
    from analysis.device_resources import bound_package
    if mode not in ("pmc", "pmc-read", "pmc-write"):
        raise ValueError("unsupported PMC mode")
    folder=folder.resolve();folder.mkdir(parents=True,exist_ok=True)
    target=folder/"result.json"
    if target.exists():
        old=json.loads(target.read_bytes())
        if old["command"][1] != "--"+mode or (case is not None and old["case"] != case):
            raise ValueError("PMC case changed")
        if old["baseline_sha256"]!=digest(baseline_path):raise ValueError("PMC baseline changed")
        for item in old["artifacts"]:
            if digest(folder/item["file"])!=item["sha256"]:raise ValueError("PMC artifact changed")
        return old
    baseline=json.loads(baseline_path.read_bytes())
    candidate,package_path,package=bound_package(baseline)
    case_key=case if case is not None else min(package["cases"],key=lambda k:math.prod(package["cases"][k]["shape"]))
    if case_key not in package["cases"]:
        raise ValueError("unknown PMC case")
    symbols=sorted({c["symbol"] for c in package["cases"][case_key]["graph"]["calls"]})
    if len(symbols)!=1:raise ValueError("PMC probe needs an unambiguous exported kernel")
    out=folder/"output";out.mkdir(exist_ok=True)
    (out/"temp").mkdir(exist_ok=True)
    with device_slot(wait_seconds=900) as slot:
        command,bind=container(folder,memory="4g")
        command+=["--cpuset-cpus","16"]
        bind(package_path,PACKAGES/package_path.name)
        bind(out,Path("/counter-output"),readonly=False)
        argv=["/opt/dtk/bin/hipprof","--"+mode,"--kernel-name",symbols[0],"-o","/counter-output/standalone",
              "-d","/counter-output/temp",sys.executable,"-m","optimization.hardware_probe","--worker",
              "--package",str(PACKAGES/package_path.name),"--case",case_key,"--calls","20"]
        script="import subprocess; raise SystemExit(subprocess.call("+repr(argv)+"))"
        try:
            run_container(folder,command,["-c",script],120,slot)
            status="process_completed"
        except RuntimeError as error:
            status="probe_failed"
    files=[]
    for path in sorted(out.rglob("*")):
        if not path.is_file():continue
        item={"file":str(path.relative_to(folder)),"sha256":digest(path),"bytes":path.stat().st_size}
        if path.suffix==".csv":
            with path.open(errors="replace") as stream:item["header"]=next(csv.reader(stream),[])
        files.append(item)
    completed=worker_result((folder/"process.log").read_text(errors="replace"),digest(package_path),case_key)
    if completed is None and status=="process_completed":status="worker_failed"
    result={"worker":completed,"baseline_report":str(baseline_path),"baseline_sha256":digest(baseline_path),
            "candidate":candidate.id,"source_manifest_sha256":candidate.manifest_sha256,
            "package_sha256":digest(package_path),"case":case_key,"kernel":symbols[0],"calls":20,
            "status":status,"command":argv,"process":json.loads((folder/"process.json").read_bytes()),
            "artifacts":files,"normal_benchmark":False,
            "validated_fields":{"bandwidth":None,"occupancy":None,"private_register_liveness":None},
            "reason":"raw vendor values require documented units and exact kernel attribution before model use"}
    save(target,result)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker",action="store_true")
    cli.add_argument("--package",type=Path)
    cli.add_argument("--case")
    cli.add_argument("--mode",default="pmc")
    cli.add_argument("--calls",type=int,default=20)
    cli.add_argument("--baseline-report",type=Path)
    cli.add_argument("--folder",type=Path)
    args=cli.parse_args()
    if not 1<=args.calls<=20:cli.error("bounded probe supports at most twenty calls")
    if args.worker:
        worker(args.package,args.case,args.calls)
    else:
        print(json.dumps(probe(args.baseline_report,args.folder,case=args.case,mode=args.mode),ensure_ascii=False))
