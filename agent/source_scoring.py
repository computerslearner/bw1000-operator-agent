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
from runner.observation import digest, evidence_path
from runner.process import save

def receipt(path):
    return {"path":str(path),"sha256":digest(path)}

def bound(item):
    path = evidence_path(item["path"])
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
        scoring_args = args
        if module == "runner.evaluate" and baseline.get("shape_spec") is not None:
            scoring_args = [*args, "--shape-spec", baseline["shape_spec"]]
        if module == "runner.evaluate" and baseline.get("engineering_context") is not None:
            scoring_args = [*scoring_args, "--engineering-context", baseline["engineering_context"]["path"]]
        path, result = score(folder/"score",module,scoring_args,run_id,packages,baseline,seconds(),slot,cpu_affinity=state["spec"].get("cpu_affinity"))
        return published(path, result)
    def published(path, result):
        if result.get("launch_binding") != baseline.get("launch_binding"):
            raise ValueError("observed scoring launcher differs from the campaign baseline")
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

def per_shape_target(row, target, shape_ids=None):
    """Require a complete-call wall target for every selected shape."""
    if target is None:
        return {"enabled": False, "target": None, "all_shapes_qualified": True, "shapes": {}}
    shapes = row.get("shapes", {})
    selected = list(shape_ids or shapes)
    details = {}
    for shape in selected:
        speedup = shapes.get(shape, {}).get("speedup") if isinstance(shapes.get(shape), dict) else None
        details[shape] = {
            "speedup": speedup,
            "target": target,
            "status": "qualified" if speedup is not None and speedup >= target else "infeasible",
            "reason": None if speedup is not None and speedup >= target else "complete-call speedup is below target",
        }
    return {"enabled": True, "target": target, "all_shapes_qualified": bool(details)
            and all(item["status"] == "qualified" for item in details.values()), "shapes": details}


def qualifies(row, calibration, protocol, *, target_speedup=None, shape_ids=None):
    target = per_shape_target(row, target_speedup, shape_ids)
    return (calibration["stable"] and row["geomean_speedup"] >= 1+calibration["min_gain"]
            and row["worst_time_regression"] <= protocol["max_shape_regression"]
            and row["max_relative_iqr"] <= protocol["max_relative_iqr"]
            and target["all_shapes_qualified"])

def launch_comparison(change, comparison_cases, candidate_cases, shape_ids):
    """Summarize actual launches for changed geometries, preserving multi-kernel order."""
    def launches(case):
        if case is None:
            return None
        return [{key: call[key] for key in ("grid", "block", "shared")}
                for call in case["graph"]["calls"]]

    return {shape: {"shape_ids": sorted(shape_ids.get(shape, ())),
                    "comparison": launches(comparison_cases.get(shape)),
                    "candidate": launches(candidate_cases.get(shape))}
            for shape in change["changed_shapes"]}


def target_scope(target, baseline_cases, candidate_cases):
    """Compare cumulative changes against the initial campaign baseline."""
    if baseline_cases.keys() != candidate_cases.keys() or target["key"] not in baseline_cases:
        raise ValueError("target scope requires identical registered shapes including the target")
    changed = sorted(key for key in baseline_cases if baseline_cases[key] != candidate_cases[key])
    return {"target": target, "changed": changed, "target_changed": target["key"] in changed,
            "unexpected": [key for key in changed if key != target["key"]],
            "matches": changed == [target["key"]]}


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
    target = s["spec"].get("target_shape")
    if target:
        if comparison_id == s["baseline"]:
            base_cases, base_package = parent_cases, parent_pkg
        else:
            _, base_cases, base_package = compiled(s["baseline"])
        change["target_scope"] = {**target_scope(target, base_cases, child_cases),
                                  "baseline_id": s["baseline"], "baseline_package": base_package}
    if s["spec"].get("operator_skill") and s["spec"]["mode"] in ("F2", "F3"):
        from runner.task_registry import get_task_adapter
        dimensions = get_task_adapter(s["task"]).task.dimensions
        shape_ids = {}
        for row in baseline["inputs"]["cases"].values():
            key = "x".join(str(row[axis]) for axis in dimensions)
            shape_ids.setdefault(key, set()).add(row["shape_id"])
        change["launch_comparison"] = launch_comparison(change, parent_cases, child_cases, shape_ids)
    save(work/"device-change.json",change)
    return change


def gate_feedback(result, gate, policy, *, target_speedup=None, shape_ids=None):
    return {"baseline_stable":gate["stable"],"baseline_max_relative_iqr":gate.get("max_relative_iqr"),
            "baseline_side_difference":gate.get("noise"),"required_speedup":1+gate["min_gain"],
            "iqr_limit":policy["max_relative_iqr"],"regression_limit":policy["max_shape_regression"],
            "regressed_shapes":[k for k,v in result["shapes"].items()
                                if 1/v["speedup"]-1 > policy["max_shape_regression"]],
            "per_shape_target": per_shape_target(result, target_speedup, shape_ids)}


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
    if "target_shape" in s["spec"] or not (work/"evaluation.stage.json").exists() or (work/"device-change.json").exists():
        change = device_change(s,work,item,baseline,slot)
        if change["equivalent_to"] or "target_shape" in s["spec"]:
            args.append("--check-only")
    path, report = stage(s,work,"evaluation","runner.evaluate",args,[cid],slot)
    data.update(evaluation=receipt(path),valid=report["status"]=="provisional_pass")
    visible = {"compile":report["compile"]["status"],"correctness":report["correctness"]["status"]}
    event = {"kind":"patch_result","candidate_id":cid,"visible":visible,"evidence":receipt(path)}
    if change is not None:
        visible["device_change"] = {k:change[k] for k in ("parent_id","comparison_id","shapes","changed_shapes","equivalent_to")}
        if "launch_comparison" in change:
            visible["device_change"]["launch_comparison"] = change["launch_comparison"]
    scope = (change or {}).get("target_scope")
    if scope:
        visible["device_change"]["target_scope"] = scope
    if not data["valid"]:
        visible["evaluation_failure"] = {"status":report["status"],"stage":report.get("stage"),
                                        "worker_exit":report.get("process",{}).get("returncode"),
                                        "detail":str(report.get("error") or "")[:500]}
        if s["spec"].get("repair_feedback") in ("v1", "v2"):
            from agent.source_repair_feedback import failure_counts
            failure = visible["evaluation_failure"]
            del failure["detail"]
            failure["failure_counts"] = failure_counts(report, s["shape_ids"])
            if s["spec"].get("repair_feedback") == "v2":
                from agent.source_repair_feedback import softmax_failure_examples
                examples = softmax_failure_examples(report, s["shape_ids"])
                if examples:
                    failure["public_failure_examples"] = examples
        return event
    if scope and not scope["matches"]:
        if change["equivalent_to"]:
            data["equivalent_to"] = change["equivalent_to"]
        data["outcome"] = "target_scope_mismatch"
        visible["outcome"] = data["outcome"]
        return event
    if change and change["equivalent_to"]:
        data.update(outcome="equivalent_device_code",equivalent_to=change["equivalent_to"])
        visible["outcome"] = data["outcome"]
        return event
    protocol = json.loads(bound(s["spec"]["config"]).read_bytes())["protocol"]
    # Single-target pairs only contain the targeted shape. Never represent
    # that gate as a ten-shape qualification.
    gate_shapes = [scope["target"]["shape_id"]] if scope else s.get("shape_ids")
    def measure(label,other,trial):
        records = item.setdefault("pair_operations",{})
        if label not in records:
            if s["used"]["pair"] >= s["spec"]["limits"]["pair"]:
                return None
            records[label] = {}
            s["used"]["pair"] += 1
            checkpoint()
        if scope:
            proof, result = pair(s,work,label,other,trial,slot,shape=scope["target"]["shape_id"])
        else:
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
    history = s["spec"].get("frozen_regression")
    if (history and scope and change["comparison_id"] == base
            and "screen" not in item.get("pair_operations", {})
            and s["used"]["pair"] < s["spec"]["limits"]["pair"]):
        from agent.source_history import reusable
        control = json.loads(bound(s["calibration"]["evidence"]).read_bytes())
        parent_pkg = json.loads(bound(scope["baseline_package"]).read_bytes())
        child_pkg = json.loads(bound(change["child_package"]).read_bytes())
        if (report.get("device_packages", {}).get(cid) == change["child_package"]["sha256"]
                and control.get("device_packages", {}).get(base) == scope["baseline_package"]["sha256"]):
            prior = reusable(history, control, report, parent_pkg, child_pkg,
                             scope["target"], s["calibration"], protocol)
            if prior:
                data["outcome"] = "historical_regression"
                visible["historical_screen_reused"] = prior
                return event
    comparison = measure("screen",base,cid)
    if comparison is None:
        data["outcome"] = "unmeasured"
        return event
    if s["spec"]["mode"] != "F0":
        if change and "launch_comparison" in change:
            visible["paired_reference_id"] = base
        visible["paired_timing"] = comparison
        visible["screen_gate"] = gate_feedback(comparison,s["calibration"],protocol,
                                                target_speedup=s["spec"].get("target_speedup"),
                                                shape_ids=gate_shapes)
    data["outcome"] = "keep_baseline"
    if not qualifies(comparison,s["calibration"],protocol,
                     target_speedup=s["spec"].get("target_speedup"), shape_ids=gate_shapes):
        return event
    for i in range(max(2,protocol["confirmation_runs"])):
        check = measure(f"confirm-{i+1}",base,cid)
        if check is None:
            data["outcome"] = "pending_confirmation"
            return event
        if not qualifies(check,s["calibration"],protocol,
                         target_speedup=s["spec"].get("target_speedup"), shape_ids=gate_shapes):
            return event
    if s["best"] != base:
        check = measure("incumbent",s["best"],cid)
        if check is None or not qualifies(check,s["calibration"],protocol,
                                          target_speedup=s["spec"].get("target_speedup"), shape_ids=gate_shapes):
            data["outcome"] = "retain_incumbent"
            return event
    if item.get("candidate_scope") == "diagnostic_only":
        data["outcome"] = "diagnostic_only"
        return event
    if scope and s["spec"].get("shape_spec"):
        data["outcome"] = "confirmed_target_only"
        return event
    s["best"] = cid
    data["outcome"] = "confirmed"
    return event
