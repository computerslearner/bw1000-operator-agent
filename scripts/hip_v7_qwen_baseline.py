"""Q01: read-only v7(v2) Qwen replay and one explicitly requested BW1000 smoke run.

Run from the isolated snapshot, never inside the original evidence directory.
No holdout evaluation. No scheduler, retry loop or promotion policy changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import geometric_mean
import subprocess
import sys
from tempfile import mkdtemp
from urllib.request import ProxyHandler, build_opener


MODEL = "Qwen3.8-Flash-Next"
URL = "http://127.0.0.1:8003/v1"
TASK = "rmsnorm_v1"
CPU = {4: 17, 5: 25, 6: 33, 7: 41}
PROTOCOL_SHA = "7150faa3691cf22cb8be51a6ae9b5553d572f9a8df35b24e80eb67e4722a6413"
MANIFEST_SHA = "073b191e100c0db7c1b9417c3920f2b3a67627a3321472f086eb183e1884e7f1"
SPEC = "configs/thesis_dev_v2_shapes.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, indent=2)
        f.write("\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(base, repo):
    """Before project imports, verify the copy against its own manifest, not just Git."""
    record = base / "protocol_record.json"
    manifest = repo.parent / "source-manifest-with-contracts.json"
    require(sha(record) == PROTOCOL_SHA, "unexpected freeze record")
    require(sha(manifest) == MANIFEST_SHA, "unexpected isolation manifest")
    protocol = read(record)
    files = read(manifest)
    for name, digest in files.items():
        path = repo / name
        require(not path.is_symlink() and sha(path) == digest, f"snapshot drift: {name}")
    require(files[protocol["config"]] == protocol["config_sha256"], "configuration drift")
    return protocol, sorted(name for name, digest in protocol["source_hashes_at_baseline"].items()
                            if files.get(name) != digest)


def contracts(protocol):
    from optimization.shape_registry import load_shape_spec, shape_set_digest, task_shapes
    from runner.task_registry import get_task_adapter

    binding = protocol["shape_binding"]
    spec = load_shape_spec(Path(SPEC))
    shape_hash = shape_set_digest(spec)
    require(binding["main"]["source"] == SPEC and shape_hash == binding["main"]["shape_set_sha256"],
            "wrong shape set")
    result = {}
    for task, hashes in binding["task_contract_sha256"].items():
        digest = get_task_adapter(task).contract_hash(shape_spec=Path(SPEC))
        ids = [r["shape_id"] for r in task_shapes(task, spec=spec)]
        require(digest == hashes["main"] and len(ids) == len(set(ids)) == 10, f"contract: {task}")
        result[task] = (digest, shape_hash, set(ids))
    require(len(result) == 10, "expected ten contracts")
    return result


def check_requests(folder, trajectory):
    states = {p.parent for p in folder.rglob("request-state.json")}
    requests = {p.parent for p in folder.rglob("request.json")}
    require(states == requests and len(states) == trajectory["cost_ledger"]["total_requests"] > 0,
            "unmatched requests")
    for path in requests:
        require(read(path / "request.json")["model"] == MODEL, "unexpected model")
    stale = 0
    for step in trajectory["rounds"]:
        redirect = step.get("cooldown_redirect")
        if not redirect:
            continue
        judge = step["judge"]
        request = read(folder / f"round-{step['round']}/coder/request.json")
        payload = json.loads(request["messages"][-1]["content"])
        require(redirect["requested"] == judge["target_regime_id"] != step["regime_id"]
                and redirect["selected"] == step["regime_id"] == payload["regime_id"]
                and payload["task_key"] == trajectory["plan"]["task_key"], "redirect identity mismatch")
        stale += payload["hypothesis"] == judge["hypothesis"]
    return len(states), stale


def wall_values(report, ids):
    rows = report["timing"]["shapes"]
    require(len(rows) == len(ids) and {r["shape_id"] for r in rows} == ids, "shape coverage")
    require(report["correctness"]["status"] == "provisional_pass"
            and report["timing"]["status"] == "diagnostic_measured", "incomplete evaluation")
    speeds = {}
    for row in rows:
        speed = row["wall_speedup"]
        require(row["primary_metric"] == "wall_group_mean_us" and math.isfinite(speed) and speed > 0,
                "invalid wall measurement")
        speeds[row["shape_id"]] = speed
    return speeds


def evaluation(root, folder, stage, task, contract, pci, bundle):
    receipt = read(folder / stage / "eval_receipt.json")
    path = (root / receipt["report_path"]).resolve()
    require(path.is_relative_to(root / "reports/evaluations") and sha(path) == receipt["report_sha256"],
            f"{task}: report path or hash")
    report = read(path)
    require(receipt["candidate_id"] == report["source_candidate_id"] == bundle
            and receipt["device_pci"] == report["device"]["pci_bus_id"] == pci
            and receipt["status"] == report["status"] == "provisional_pass"
            and receipt["check_only"] is False and report["is_fixture"] is False
            and report["task_key"] == task and report["task_hash"] == contract[0]
            and report["shape_set_sha256"] == contract[1], f"{task}: evaluation identity")
    return wall_values(report, contract[2])


def campaign(root, folder, task, contract, *, selected=None):
    from analysis.hip_skeleton_audit import audit_skeleton_campaign
    from optimization.hip_live_runner import validate_compute_card_selection

    audit = audit_skeleton_campaign(folder, holdout_specs=[])
    require(audit["verdict"] == "PASS" and audit["task_key"] == task, f"{task}: receipt audit")
    trajectory = read(folder / "trajectory.json")
    plan, final = trajectory["plan"], trajectory["final_eval"]
    require(plan["arm"] == "full_isa_pmc" and plan["regime_mode"] == "prior"
            and plan["from_scratch"] and plan["shape_spec"] == SPEC
            and trajectory["generation"]["status"] == "passed"
            and trajectory["portfolio"]["task_hash"] == contract[0]
            and final["final_eval_status"] == "provisional_pass", f"{task}: campaign identity")
    requests, stale = check_requests(folder, trajectory)
    device = read(folder / "device-selection.json")["selected"]
    card, pci = device["runtime_index"], device["pci_bus_id"]
    validate_compute_card_selection(card, pci)
    require(card == plan["device_index"] and pci == plan["device_pci"], "device plan mismatch")
    rounds = len(trajectory["rounds"])
    if selected is None:
        original = read(folder / "audit.json")
        require(original["verdict"] == "PASS" and original["task_key"] == task
                and original["receipts_verified"] == requests, f"{task}: archived audit")
    else:
        require(card == selected["runtime_index"] and pci == selected["pci_bus_id"]
                and rounds == plan["rounds"] == 1 and not final.get("holdout"), "smoke run scope")
    evaluation(root, folder, "round-0/g0-eval", task, contract, pci, final["g0_bundle_id"])
    raw = evaluation(root, folder, "final/final-eval", task, contract, pci, final["final_bundle_id"])
    rounded = {key: round(value, 4) for key, value in raw.items()}
    require(rounded == {k: v["vs_pytorch_speedup"] for k, v in final["final_metrics"].items()},
            f"{task}: trajectory differs from wall measurements")
    mean = round(geometric_mean(rounded.values()), 4)
    hits = sum(value >= 1.5 for value in rounded.values())
    summary = trajectory["summary"]
    require(mean == summary["geomean_opt_vs_pytorch"] and hits == summary["pass_1_5x_opt"],
            f"{task}: inconsistent summary")
    ledger = trajectory["cost_ledger"]
    return {"rounds": rounds, "requests": requests, "same_hypothesis_after_redirect": stale,
            "redirects": ledger["cooldown_redirects"], "wall_geomean": mean, "hits": hits,
            "gate3_decisions": ledger["gate3_promoted"] + ledger["gate3_rejected"],
            "pci": pci, "trajectory_sha256": sha(folder / "trajectory.json")}, list(raw.values())


def prior_folders(parent, tasks):
    result = {}
    for path in sorted(parent.glob("*/*-v2-*/trajectory.json")):
        task = path.parent.parent.name
        require(task in tasks and task not in result, f"unexpected or duplicate v2 run: {task}")
        result[task] = path.parent
    require(set(result) == set(tasks), "incomplete v2 prior runs")
    return result


def history(base, tasks):
    rows, speeds = {}, []
    for task, folder in prior_folders(base / "results/formal_runs/qwen38_prior", tasks).items():
        rows[task], values = campaign(base, folder, task, tasks[task])
        speeds.extend(values)
    totals = {key: sum(row[key] for row in rows.values())
              for key in ("rounds", "requests", "same_hypothesis_after_redirect", "redirects")}
    totals.update(shapes=len(speeds), hits=sum(v >= 1.5 for v in speeds),
                  wall_geomean=round(geometric_mean(speeds), 4))
    require((totals["shapes"], totals["rounds"], totals["redirects"],
             totals["same_hypothesis_after_redirect"], totals["hits"], totals["wall_geomean"])
            == (100, 86, 11, 11, 90, 3.7070), "v7(v2) historical totals changed")
    return {"tasks": rows, "totals": totals}


def admit(folder, devices, expected, rows, select):
    # Keep the observation even if mapping, completeness or resource checks fail.
    save(folder / "observations.json", rows)
    require(devices == expected and len(devices) == len(rows) == 8, "device mapping drift")
    for device, row in zip(devices, rows):
        require(all(row[k] == device[k] for k in ("pci_bus_id", "runtime_index"))
                and len(row["samples"]) == 5, "incomplete eight-card scan")
    try:
        return select(rows, preferred_card=None, min_free_gib=40, max_busy=10)
    except RuntimeError as error:
        if str(error) != "no card meets the frozen load and free-memory limits":
            raise
        return None


def smoke(repo, folder, tasks):
    from optimization.hip_live_runner import select_compute_card_from_observations
    from runner.device_pool import binding_environment, enumerate_hip, scan

    devices = enumerate_hip()
    selected = admit(folder, devices, read(repo / "env/device_mapping.json")["devices"],
                     scan(devices, samples=5, interval=0.25), select_compute_card_from_observations)
    if selected is None:
        return {"status": "NO_ELIGIBLE_CARD", "launched": False}
    card = selected["runtime_index"]
    cpu = str(CPU[card])
    with build_opener(ProxyHandler({})).open(URL + "/models", timeout=10) as response:
        require([m["id"] for m in json.load(response)["data"]] == [MODEL], "model service mismatch")
    run = folder / "rmsnorm"
    cmd = [
        "taskset", "-c", cpu, sys.executable, "-B", "-m", "agent.hip_skeleton_agent", "run",
        "--task", TASK, "--card", str(card), "--cpu-affinity", cpu,
        "--model-url", URL, "--model-name", MODEL, "--wire-api", "chat", "--arm", "full_isa_pmc",
        "--rounds", "1", "--max-repairs", "2", "--max-tokens", "12288", "--gen-max-tokens", "12288",
        "--timeout-s", "900", "--llm-retries", "0", "--allow-custom-splits", "--max-custom-splits", "1",
        "--regime-mode", "prior", "--holdout-spec", str(folder / "disabled.json"),
        "--shape-spec", SPEC, "--enable-slot-patch", "--from-scratch", "--gen-max-repairs", "3",
        "--min-free-gib", "40", "--max-busy", "10", "--out", str(run),
    ]
    save(folder / "launch.json", {"command": cmd, "selected": selected})
    with (folder / "run.log").open("xb") as log:
        subprocess.run(cmd, check=True, env=binding_environment(selected), stdout=log, stderr=subprocess.STDOUT)
    row, _ = campaign(repo, run, TASK, tasks[TASK], selected=selected)
    return {"status": "SMOKE_VERIFIED", "launched": True, "task": row}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "smoke"))
    parser.add_argument("--base", required=True, type=Path, help="read-only v7(v2) execution directory")
    args = parser.parse_args()
    repo = Path.cwd().resolve()
    base = args.base.resolve()
    require(repo.name == "repo" and not repo.parent.is_relative_to(base)
            and not base.is_relative_to(repo.parent), "use an isolated working directory")
    os.umask(0o077)
    protocol, drift = snapshot(base, repo)
    tasks = contracts(protocol)
    folder = Path(mkdtemp(prefix=args.action + "-", dir=repo.parent / "observations"))
    print(folder, flush=True)
    result = {"protocol_sha256": PROTOCOL_SHA, "manifest_sha256": MANIFEST_SHA,
              "tool_sha256": sha(Path(__file__)), "model": MODEL,
              "different_from_git_baseline": drift, "formal_performance_eligible": False}
    try:
        result["history"] = history(base, tasks)
        if args.action == "smoke":
            require(os.environ.get("HLK_FORBID_CTYPE_FALLBACK") == "1", "native launcher required")
            import torch
            import runner._hip_launch as native
            result["torch"] = torch.__version__
            result["native_sha256"] = sha(Path(native.__file__))
            require(result["native_sha256"] == read(repo.parent / "source-manifest-with-contracts.json")
                    [Path(native.__file__).relative_to(repo).as_posix()], "unverified native launcher")
            result["smoke"] = smoke(repo, folder, tasks)
    except Exception as error:
        result["failure_type"] = type(error).__name__
        raise
    finally:
        save(folder / "receipt.json", result)
    print(result["history"]["totals"])
    if args.action == "smoke":
        print(result["smoke"])
        if not result["smoke"]["launched"]:
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
