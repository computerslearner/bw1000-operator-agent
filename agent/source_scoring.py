"""Budgeted device-only evaluation, noise calibration and independent confirmation."""
import hashlib
import json
import time
from pathlib import Path

from agent.backend import comparison_summary
from optimization.candidates import CandidateStore
from optimization.device_worker import compile_package, score
from optimization.jobs import run_stage
from runner.contract import ROOT, report_run_id
from runner.observation import digest
from runner.process import save

def receipt(path):
    return {"path":str(path),"sha256":digest(path)}

def bound(item):
    path = Path(item["path"])
    if digest(path) != item["sha256"]:
        raise ValueError("bound report changed")
    return path

def stage(state, work, label, module, args, ids, slot):
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    baseline = json.loads(bound(state["spec"]["baseline"]).read_bytes())
    deadline = state["started"]+state["spec"]["limits"]["wall"]
    def seconds():
        left = min(240, deadline-time.time())
        if left <= 0:
            raise TimeoutError("campaign wall budget exhausted")
        return left
    def invoke(folder,*unused,run_id):
        context=baseline
        if module=="runner.evaluate":
            from runner.contract import positive_integer
            plan=dict(baseline["plan"])
            for name,limit in (("block",65536),("threads",1024)):
                flag="--"+name
                if flag in args:
                    value=int(args[args.index(flag)+1])
                    positive_integer(value,name)
                    if value>limit:raise ValueError("scoring plan exceeds execution limits")
                    plan[name]=value
            context={**baseline,"plan":plan}
        packages = [compile_package(folder/("compile-"+cid),CandidateStore().load(cid),context,seconds(),slot)
                    for cid in dict.fromkeys(ids)]
        if module == "runner.evaluate":
            from runner.task_registry import read_catalog
            from agent.numeric_probes import verify
            binding=read_catalog().get(baseline.get("task_key"),{}).get("generation",{}).get("numeric_probe")
            if binding is not None:
                for cid,package in zip(dict.fromkeys(ids),packages):
                    verify(folder/("numeric-probe-"+cid),package,binding,CandidateStore().load(cid),slot)
        path, result = score(folder/"score",module,args,run_id,packages,baseline,seconds(),slot,cpu_affinity=state["spec"].get("cpu_affinity"))
        return published(path, result)
    def published(path, result):
        expected = state["spec"].get("cpu_affinity")
        if module == "runner.compare" and expected is not None and result.get("cpu_affinity") != expected:
            raise ValueError("observed scoring CPU set differs from protocol")
        if module == "runner.profile" and result["status"] == "captured" and result["analysis"]["status"] != "analyzed":
            from runner.profile import analyze_profile
            analyze_profile(path.parent)
            result = json.loads(path.read_bytes())
        return path,result
    def recover(run_id):
        kind,name = {"runner.evaluate":("evaluations","report.json"),"runner.compare":("comparisons","report.json"),
                     "runner.profile":("profiles","metadata.json")}[module]
        path = ROOT/"reports"/kind/report_run_id(run_id)/name
        if path.exists():
            result = json.loads(path.read_bytes())
            if result.get("execution_backend") != "isolated-device" or set(result["device_packages"]) != set(ids):
                raise ValueError("report does not match reserved device packages")
            return published(path,result)
        return None
    return run_stage(work,label,[module,*args,*ids],invoke,maximum_attempts=1,recover=recover)

def pair(s, work, label, base, child, slot, shape=None):
    paths = [bound(s["candidates"][cid]["evaluation"]) for cid in (base,child)]
    args = ["--experiment","source-bundle","--baseline-report",str(paths[0]),"--candidate-report",str(paths[1])]
    if shape is not None:
        args += ["--shape-id",shape]
    path,report = stage(s,work,label,"runner.compare",args,[base,child],slot)
    if report["status"] != "diagnostic_measured":
        raise ValueError("device pair failed: "+report["status"])
    if shape is not None:
        report = {**report,"full_shape_ids":[shape]}
    return receipt(path),comparison_summary(report)

def noise_gate(control, protocol):
    noise = max(max(row["speedup"],1/row["speedup"])-1 for row in control["shapes"].values())
    return {"stable":max(noise,control["max_relative_iqr"]) <= protocol["max_relative_iqr"],
            "max_relative_iqr":control["max_relative_iqr"],
            "noise":noise,"min_gain":max(protocol["min_gain_floor"],3*noise)}

def qualifies(row, calibration, protocol):
    return (calibration["stable"] and row["geomean_speedup"] >= 1+calibration["min_gain"]
            and row["worst_time_regression"] <= protocol["max_shape_regression"]
            and row["max_relative_iqr"] <= protocol["max_relative_iqr"])

def device_change(s, work, item, baseline, slot):
    def compiled(cid):
        remaining = s["started"] + s["spec"]["limits"]["wall"] - time.time()
        if remaining <= 0:
            raise TimeoutError("campaign wall budget exhausted")
        package = compile_package(work/("inspect-"+cid),CandidateStore().load(cid),baseline,min(240,remaining),slot)
        payload = json.loads(package.read_bytes())
        # Only the source manifest identity differs for byte-identical builds.
        payload.pop("manifest")
        canonical = json.dumps(payload,sort_keys=True,separators=(",",":")).encode()
        return hashlib.sha256(canonical).hexdigest(),payload["cases"],receipt(package)
    cid, parent = item["child"], item["candidate_id"]
    child_hash, child_cases, child_pkg = compiled(cid)
    comparison_id = parent if s["candidates"][parent]["valid"] else s["baseline"]
    parent_hash, parent_cases, parent_pkg = compiled(comparison_id)
    s["candidates"][comparison_id]["device_signature"] = parent_hash
    s["candidates"][cid]["device_signature"] = child_hash
    equivalent = next((key for key,row in s["candidates"].items()
                       if key != cid and row["valid"] and row.get("device_signature")==child_hash
                       and not row.get("equivalent_to")),None)
    keys = sorted(parent_cases.keys() | child_cases.keys())
    change = {"parent_id":parent,"comparison_id":comparison_id,"comparison_package":parent_pkg,"child_package":child_pkg,
              "shapes":len(keys),"changed_shapes":[k for k in keys if parent_cases.get(k)!=child_cases.get(k)],
              "equivalent_to":equivalent}
    save(work/"device-change.json",change)
    return change


def gate_feedback(result, gate, policy):
    return {"baseline_stable":gate["stable"],"baseline_max_relative_iqr":gate.get("max_relative_iqr"),
            "baseline_side_difference":gate.get("noise"),"required_speedup":1+gate["min_gain"],
            "iqr_limit":policy["max_relative_iqr"],"regression_limit":policy["max_shape_regression"],
            "regressed_shapes":[k for k,v in result["shapes"].items()
                                if 1/v["speedup"]-1 > policy["max_shape_regression"]]}


def assess(s,work,item,slot,checkpoint):
    cid = item["child"]
    child = CandidateStore().load(cid)
    if child.manifest_sha256 != item["manifest"] or child.manifest["parent_id"] != item["candidate_id"]:
        raise ValueError("child/parent binding changed")
    baseline = json.loads(bound(s["spec"]["baseline"]).read_bytes())
    data = s["candidates"].setdefault(cid,{"manifest":child.manifest_sha256,"files":child.manifest["files"],
                                           "valid":False,"introduced_by":str(work)})
    args = ["--task",s["task"],"--scope","all","--candidate-id",cid]
    for k,v in baseline["plan"].items():
        args += ["--"+k,str(v)]
    # A pre-upgrade in-flight evaluation retains its reserved CLI arguments.
    change = None
    if not (work/"evaluation.stage.json").exists() or (work/"device-change.json").exists():
        change = device_change(s,work,item,baseline,slot)
        if change["equivalent_to"]:
            args.append("--check-only")
    path, report = stage(s,work,"evaluation","runner.evaluate",args,[cid],slot)
    data.update(evaluation=receipt(path),valid=report["status"]=="provisional_pass")
    visible = {"compile":report["compile"]["status"],"correctness":report["correctness"]["status"]}
    event = {"kind":"patch_result","candidate_id":cid,"visible":visible,"evidence":receipt(path)}
    if change is not None:
        visible["device_change"] = {k:change[k] for k in ("parent_id","comparison_id","shapes","changed_shapes","equivalent_to")}
    if not data["valid"]:
        visible["evaluation_failure"] = {"status":report["status"],"stage":report.get("stage"),
                                        "worker_exit":report.get("process",{}).get("returncode"),
                                        "detail":str(report.get("error") or "")[:500]}
        return event
    if change and change["equivalent_to"]:
        data.update(outcome="equivalent_device_code",equivalent_to=change["equivalent_to"])
        visible["outcome"] = data["outcome"]
        return event
    protocol = json.loads(bound(s["spec"]["config"]).read_bytes())["protocol"]
    def measure(label,other,trial):
        records = item.setdefault("pair_operations",{})
        if label not in records:
            if s["used"]["pair"] >= s["spec"]["limits"]["pair"]:
                return None
            records[label] = {}
            s["used"]["pair"] += 1
            checkpoint()
        proof, result = pair(s,work,label,other,trial,slot)
        records[label] = proof
        return result
    base = s["baseline"]
    if "calibration" not in s:
        control = measure("self-control",base,base)
        if control is None:
            data["outcome"] = "pending_calibration"
            return event
        s["calibration"] = noise_gate(control,protocol) | {"evidence":item["pair_operations"]["self-control"]}
        checkpoint()
    comparison = measure("screen",base,cid)
    if comparison is None:
        data["outcome"] = "unmeasured"
        return event
    if s["spec"]["mode"] != "F0":
        visible["paired_timing"] = comparison
        visible["screen_gate"] = gate_feedback(comparison,s["calibration"],protocol)
    data["outcome"] = "keep_baseline"
    if not qualifies(comparison,s["calibration"],protocol):
        return event
    for i in range(max(2,protocol["confirmation_runs"])):
        check = measure(f"confirm-{i+1}",base,cid)
        if check is None:
            data["outcome"] = "pending_confirmation"
            return event
        if not qualifies(check,s["calibration"],protocol):
            return event
    if s["best"] != base:
        check = measure("incumbent",s["best"],cid)
        if check is None or not qualifies(check,s["calibration"],protocol):
            data["outcome"] = "retain_incumbent"
            return event
    s["best"] = cid
    data["outcome"] = "confirmed"
    return event
