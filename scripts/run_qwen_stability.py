"""BW1000 development-only Qwen stability trials. No frozen campaign is resumed."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

from optimization.shape_gates import assess_windows
from scripts.run_hip_v8_campaign import scan_secrets

ROOT = Path(__file__).resolve().parents[1]
SPEC = "configs/thesis_dev_v2_shapes.json"
PCI, CARD, CPU = "0000:b8:00.0", 5, 112
MODEL = "Qwen3.8-Flash-Next"
URL = "http://127.0.0.1:8003/v1"
TASKS = ("rmsnorm_v1", "residual_rmsnorm_v1", "matmul_v1")
FINAL = Path("/home/ubuntu/tmp/hip-v9-final-freeze-20261229")
PILOT = Path("/home/ubuntu/tmp/hip-forge-v9-20261228")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        f.write("\n")


def check_scan(out):
    if scan_secrets(out):
        raise RuntimeError("receipt scan failed; do not transfer")


def decisions(windows, groups):
    """One fixed comparison per shape. Never combine or time a synthetic winner."""
    sids = [sid for ids in groups.values() for sid in ids]
    require(groups and all(groups.values()), "empty regime")
    require(len(sids) == len(set(sids)), "overlapping regimes")
    for window in windows:
        require(set(window["summary"]["shapes"]) == set(sids), "window coverage")
    global_assessment = assess_windows(windows, sids)
    results = {}
    for rid, ids in groups.items():
        assessment = assess_windows(windows, ids)
        control_iqr = max(w["summary"]["shapes"][sid][side]["relative_iqr"]
                          for w in windows[:2] for sid in ids for side in ("reference", "candidate"))
        noise = max(g["noise"] for g in assessment["gates"])
        aa_ok = max(noise, control_iqr) <= .04
        for shape in assessment["shapes"].values():
            shape["qualified"] = (aa_ok and shape["status"] == "gain"
                                  and max(shape["relative_iqrs"]) <= .04)
        results[rid] = {**assessment, "aa_max_iqr": control_iqr, "aa_ok": aa_ok,
                        "recommend_history": all(x["qualified"] for x in assessment["shapes"].values())}
    # Whole-task promotion would also require the global noise threshold.
    eligible = (all(x["recommend_history"] for x in results.values()) and
                all(x["status"] == "gain" for x in global_assessment["shapes"].values()))
    return {"regimes": results, "whole_task_eligible": eligible,
            "global_assessment": global_assessment}


def historical_run(task, side):
    if side == "parent":
        return FINAL, FINAL / "runs/qwen38_prior" / task / "seed2026-a1"
    require(side == "history", "unknown candidate role")
    run = PILOT / "runs/track_a" / task
    return PILOT, run / "seed1-a2" if task == "matmul_v1" else run


def verify_origin(run, task):
    plan = read(run / "campaign_plan.json")
    traj = read(run / "trajectory.json")
    request = read(run / "round-0/gen-coder/request-state.json")
    require(plan == traj["plan"] and plan["task_key"] == task, "unbound plan")
    require(plan["device_index"] == CARD and plan["device_pci"] == PCI
            and plan["cpu_affinity"] == [CPU], "unexpected historical binding")
    require(request["model"] == MODEL and request["base_url"].rstrip("/") == URL,
            "unexpected historical model")
    require(plan["regime_mode"] == "prior" and not plan["enable_extended_catalog"], "wrong arm")
    return traj


def import_bundle(task, side, target):
    from optimization.candidates import CandidateStore, task_contract_hash

    old, run = historical_run(task, side)
    trajectory = verify_origin(run, task)
    require(read(run / "audit.json")["verdict"] == "PASS", "missing PASS")
    require(digest(old / "repo" / SPEC) == digest(ROOT / SPEC), "shape spec drift")
    contract = task_contract_hash(task, SPEC)
    portfolio = trajectory["portfolio"]
    require(contract == portfolio["task_hash"], "contract drift")
    bundle_id = trajectory["final_eval"]["final_bundle_id"]
    src = CandidateStore(old / "repo/results/source_candidates").load(
        bundle_id, task_key=task, task_hash=contract)
    for rid, meta in portfolio["variants"].items():
        data = src.files[f"kernels/{rid}.hip"]
        # Bundle serialization appends a missing terminal LF.
        forms = [data, data.removesuffix(b"\n")]
        require(meta["source_sha256"] in {hashlib.sha256(b).hexdigest() for b in forms},
                "source and trajectory differ")
    dest = target.directory / bundle_id
    if not dest.exists():
        src.materialize(dest)
    target.load(bundle_id, task_key=task, task_hash=contract)
    return {"id": bundle_id, "contract": contract, "source_run": str(run),
            "trajectory_sha256": digest(run / "trajectory.json"),
            "audit_sha256": digest(run / "audit.json"), "splits": portfolio["custom_splits"],
            "variants": portfolio["variants"]}


def engine_for(task, out):
    from agent.hip_skeleton_agent import LiveBW1000EvaluationEngine
    from optimization.hip_live_runner import admit_bw1000_compute_card, resolve_numa_local_cpu
    from optimization.shape_registry import load_shape_spec, task_shapes

    require(Path.cwd() == ROOT, "launch from repository root")
    require(os.environ.get("HLK_FORBID_CTYPE_FALLBACK") == "1", "native launch required")
    require(os.environ.get("HIP_VISIBLE_DEVICES") == str(CARD) and
            os.environ.get("HLK_DEVICE_PCI") == PCI, "device mask")
    require(os.sched_getaffinity(0) == {CPU}, "pin CPU before launching")
    card, env = admit_bw1000_compute_card(out / "device-selection.json", preferred_card=CARD,
                                          min_free_gib=40, max_busy=10, samples=5)
    require(card["runtime_index"] == CARD and card["pci_bus_id"] == PCI, "wrong physical device")
    numa = resolve_numa_local_cpu(CARD, PCI)
    require(CPU in numa["local_cpus"], "CPU not local")
    card.update(cpu_affinity=[CPU], card_numa_node=numa["numa_node"], cpu_affinity_local_numa=True)
    import torch  # native launcher links libtorch_python
    from runner import _hip_launch
    require(torch.version.hip and _hip_launch.__file__, "HIP binding unavailable")
    save(out / "environment.json", {"task": task, "pci": PCI, "cpu": CPU, "card": CARD,
         "torch": torch.__version__, "hip": torch.version.hip, "native_sha256": digest(Path(_hip_launch.__file__)),
         "shape_spec_sha256": digest(ROOT / SPEC), "driver_sha256": digest(Path(__file__)),
         "formal_performance_eligible": False})
    engine = LiveBW1000EvaluationEngine(task_key=task, selected_card=card, bound_env=env,
                                        shape_spec=SPEC, cpu_affinity=[CPU],
                                        holdout_spec="configs/hip_v7_formal_holdout_v1.json")
    rows = task_shapes(task, spec=load_shape_spec(SPEC))
    require(len({r["shape_id"] for r in rows}) == len(rows) == 10, "expected ten development shapes")
    return engine, rows


def compare(task, out):
    from optimization.hip_multishape import partition_task_shapes
    engine, rows = engine_for(task, out)
    pair = {side: import_bundle(task, side, engine.store) for side in ("parent", "history")}
    require(pair["parent"]["id"] != pair["history"]["id"], "self comparison")
    save(out / "candidates.json", pair)
    for side, meta in pair.items():
        report, path = engine.evaluator.run_evaluate_cli(meta["id"], out / side, check_only=True)
        require(path and report["status"] == "provisional_pass", f"{side}: correctness not confirmed")
        require(report["device"]["pci_bus_id"].lower() == PCI, "evaluation PCI")
        print(task, side, "correctness PASS", flush=True)
    ids = [r["shape_id"] for r in rows]
    groups = partition_task_shapes(task, rows, custom_splits=pair["parent"]["splits"])
    groups = {rid: [r["shape_id"] for r in group] for rid, group in groups.items()}
    windows = engine.evaluator.compare_five_windows(
        pair["parent"]["id"], pair["history"]["id"], ids, out / "pairs", invalidate_aa_cache=True)
    save(out / "windows.json", windows)
    return {"task": task, **decisions(windows, groups)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    try:
        result = compare(args.task, out)
        save(out / "result.json", {**result, "elapsed_s": time.monotonic() - start,
                                   "formal_performance_eligible": False})
    finally:
        check_scan(out)
    print(args.task, "completed; receipt scan clean", flush=True)


if __name__ == "__main__":
    main()
