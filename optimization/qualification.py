"""Freeze and replay a development qualification of one source-campaign candidate."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from agent.source_campaign import location
from agent.source_scoring import bound, noise_gate, pair, qualifies, receipt
from optimization.jobs import device_slot
from optimization.isolation import DEFAULT_IMAGE, IMAGE
from runner.contract import ROOT
from runner.observation import evaluation_report, observation_task
from runner.process import save


def freeze(campaign, child, *, cpu_affinity=None):
    origin = location(campaign) / "campaign.json"
    state = json.loads(origin.read_bytes())
    if state["spec"].get("scoring_image", DEFAULT_IMAGE) != IMAGE:
        raise ValueError("qualification image differs from the frozen campaign")
    base = state["baseline"]
    if child == base or not state["candidates"].get(child, {}).get("valid"):
        raise ValueError("select a distinct candidate that passed correctness")
    if state["candidates"][child].get("equivalent_to"):
        raise ValueError("candidate compiled to an already validated device package")
    reports = {}
    for cid in (base, child):
        item = state["candidates"][cid]
        path, report, checksum = evaluation_report(bound(item["evaluation"]))
        task, rows = observation_task(report, full=True)
        if (report["source_candidate_id"] != cid or task.key != state["task"]
                or report["source_manifest_sha256"] != item["manifest"]):
            raise ValueError("source evaluation identity changed")
        reports[cid] = {"evaluation": {"path":str(path),"sha256":checksum}, "manifest":item["manifest"]}
        if cid == base:
            baseline = report
        elif any(report[k] != baseline[k] for k in ("inputs","plan","environment_id","task_hash","timing_protocol_id")):
            raise ValueError("source evaluations have different contracts")
    config = json.loads(bound(state["spec"]["config"]).read_bytes())
    policy = config["protocol"]
    configured = config.get("runtime", {}).get("cpu_affinity")
    cpus = configured if cpu_affinity is None else cpu_affinity
    if (not cpus or any(type(core) is not int or core < 0 for core in cpus)
            or len(set(cpus)) != len(cpus) or (configured and sorted(configured) != sorted(cpus))):
        raise ValueError("qualification requires an explicit, consistent scoring CPU set")
    selected = {k:policy[k] for k in ("min_gain_floor","max_relative_iqr","max_shape_regression","confirmation_runs")}
    code = {}
    for directory in ("runner","optimization","agent"):
        for path in sorted((ROOT/directory).glob("*.py")):
            code[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    target = state["spec"].get("target_speedup")
    return {"schema":1,"scope":"development","task":state["task"],"origin":receipt(origin),"baseline":base,
            **({"target_speedup":target} if target is not None else {}),
            "child":child,"candidates":reports,"task_hash":baseline["task_hash"],"tolerance":baseline["tolerance_record"],
            "shapes":[r["shape_id"] for r in rows],"timing_protocol":baseline["timing_protocol_id"],
            "device":baseline["device"],"image":IMAGE,"cpu_affinity":sorted(cpus),
            "protocol":selected,"controls":2,"confirmations":max(2,selected["confirmation_runs"]),
            "wall_seconds":1800,"source_sha256":code,"formal_performance_eligible":False}


def decision(gates, screen, confirmations, policy, *, target_speedup=None):
    min_gain = max(g["min_gain"] for g in gates)
    gate = {"stable":all(g["stable"] for g in gates),"min_gain":min_gain}
    if not gate["stable"]:
        return "unstable_self_control"
    if not qualifies(screen,gate,policy,target_speedup=target_speedup):
        return "screen_failed"
    if any(not qualifies(result,gate,policy,target_speedup=target_speedup) for result in confirmations):
        return "confirmation_failed"
    if len(confirmations) < max(2,policy["confirmation_runs"]):
        return "needs_confirmation"
    return "confirmed_development"


def idle_sample(sample, maximum):
    rows = sample.get("samples", [])
    return bool(rows) and all(isinstance(r.get(k), int) and 0 <= r[k] <= maximum
                              for r in rows for k in ("gpu_busy_percent", "mem_busy_percent"))


def run(campaign, child, trial=None, *, cpu_affinity=None, window=None, max_start_busy=None, complete_windows=False):
    manifest = freeze(campaign, child, cpu_affinity=cpu_affinity)
    if complete_windows:
        manifest["complete_windows"] = True
    if window is not None:
        opens, closes = window
        if not (type(opens) is int and type(closes) is int and opens < closes):
            raise ValueError("invalid acquisition window")
        manifest["window_unix"] = [opens, closes]
    if max_start_busy is not None:
        if window is None or type(max_start_busy) is not int or not 0 <= max_start_busy <= 100:
            raise ValueError("initial load gate requires a window and a percentage from 0 to 100")
        manifest["admission"] = {"max_gpu_and_mem_busy_percent":max_start_busy,"samples":5,"interval_seconds":0.25}
    if trial is not None:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}",trial):
            raise ValueError("invalid independent trial ID")
        manifest["trial"] = trial
    identity = hashlib.sha256(json.dumps(manifest,sort_keys=True,allow_nan=False).encode()).hexdigest()
    folder = ROOT/"results/source_optimization/qualifications"/identity
    with device_slot(folder/".lock"):
        plan = folder/"manifest.json"
        if plan.exists() and json.loads(plan.read_bytes()) != manifest:
            raise ValueError("qualification manifest changed")
        if not plan.exists():
            save(plan,manifest)
        result_path = folder/"qualification.json"
        if result_path.exists():
            previous = json.loads(result_path.read_bytes())
            if previous["manifest_sha256"] != receipt(plan)["sha256"]:
                raise ValueError("qualification manifest checksum changed")
            for row in previous["runs"]:
                bound(row["report"])
            if previous["status"] != "running":
                return result_path,previous
        else:
            previous = {"manifest_sha256":receipt(plan)["sha256"],"started":time.time(),"status":"running","runs":[]}
            save(result_path,previous)
        base, policy = manifest["baseline"],manifest["protocol"]
        state = {"spec":{"baseline":manifest["candidates"][base]["evaluation"],"cpu_affinity":manifest["cpu_affinity"],
                         "limits":{"wall":manifest["wall_seconds"]}},
                 "started":previous["started"],"candidates":manifest["candidates"]}
        def measure(label,candidate,slot):
            proof,summary = pair(state,folder,label,base,candidate,slot)
            report = json.loads(bound(proof).read_bytes())
            if (report.get("cpu_affinity") != manifest["cpu_affinity"] or report["scoring_image"] != manifest["image"]
                    or report["task_hash"] != manifest["task_hash"] or report["timing_protocol_id"] != manifest["timing_protocol"]
                    or report["full_shape_ids"] != manifest["shapes"] or report["device"] != manifest["device"]
                    or [r["source_candidate_id"] for r in report["input_reports"]] != [base,candidate]):
                raise ValueError("measurement differs from the frozen qualification")
            row = {"label":label,"report":proof,"summary":summary,"host_load":report.get("host_load")}
            existing = next((r for r in previous["runs"] if r["label"]==label),None)
            if existing and existing != row:
                raise ValueError("completed measurement changed")
            if not existing:
                previous["runs"].append(row)
                save(result_path,previous)
            return summary
        if window:
            while time.time() < opens:
                time.sleep(min(30, opens - time.time()))
            if time.time() >= closes:
                previous.update(status="window_missed", selected=base)
                save(result_path, previous)
                return result_path, previous
            state["spec"]["limits"]["wall"] = min(manifest["wall_seconds"], closes - state["started"])
        with device_slot(wait_seconds=min(900, max(1, closes - time.time())) if window else 900) as slot:
            if window and time.time() >= closes:
                previous.update(status="window_missed", selected=base)
                save(result_path, previous)
                return result_path, previous
            if max_start_busy is not None:
                from runner.environment import pci_load_window
                load = pci_load_window(manifest["device"]["pci_bus_id"], samples=5, interval=0.25)
                previous["admission_load"] = load
                if not idle_sample(load, max_start_busy):
                    previous.update(status="start_load_exceeded", selected=base)
                    save(result_path, previous)
                    return result_path, previous
                save(result_path, previous)
            gates = [noise_gate(measure(f"control-{i+1}",base,slot),policy) for i in range(manifest["controls"])]
            screen = measure("screen",child,slot)
            confirmations = []
            target = manifest.get("target_speedup")
            status = decision(gates,screen,confirmations,policy,target_speedup=target)
            while (status == "needs_confirmation"
                   or (complete_windows and len(confirmations) < manifest["confirmations"])):
                confirmations.append(measure(f"confirm-{len(confirmations)+1}",child,slot))
                status = decision(gates,screen,confirmations,policy,target_speedup=target)
        if window and time.time() > closes:
            status = "window_expired"
        previous.update(status=status,gates=gates,selected=child if status=="confirmed_development" else base)
        save(result_path,previous)
        return result_path,previous


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("campaign")
    cli.add_argument("candidate")
    cli.add_argument("--trial",help="identify a separately scheduled acquisition window")
    cli.add_argument("--cpu", type=int, nargs="+")
    cli.add_argument("--window-unix", type=int, nargs=2, metavar=("OPEN", "CLOSE"))
    cli.add_argument("--max-start-busy", type=int)
    cli.add_argument("--complete-windows", action="store_true",
                     help="collect every independent window even when the initial screen fails")
    args = cli.parse_args()
    path,result = run(args.campaign,args.candidate,args.trial,cpu_affinity=args.cpu,window=args.window_unix,max_start_busy=args.max_start_busy,complete_windows=args.complete_windows)
    print(json.dumps({"report":str(path),"status":result["status"],"selected":result["selected"]}))
