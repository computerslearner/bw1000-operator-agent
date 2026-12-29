"""Read-only reconciliation of v9 Qwen pilot arms and per-regime hint triggers."""
from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from pathlib import Path

PILOT = Path(__file__).resolve().parents[1] / "流程/实施证据/hip_v9_qwen_opt_v1"
SEEDS = (101, 102, 103)


def read(path: Path):
    return json.loads(path.read_bytes())


def observation(run, task, mode, seed):
    if not run.exists():
        return {"status": "missing"}
    if not all((run / name).is_file() for name in ("campaign_plan.json", "audit.json", "trajectory.json")):
        return {"status": "incomplete"}
    plan, audit, traj = (read(run / name) for name in ("campaign_plan.json", "audit.json", "trajectory.json"))
    expected = {"task_key": task, "skill_memory_mode": mode, "seed": seed,
                "device_index": 5, "device_pci": "0000:b8:00.0", "arm": "full_isa_pmc",
                "regime_mode": "prior", "enable_extended_catalog": False}
    if plan != traj["plan"] or any(plan.get(k) != v for k, v in expected.items()):
        raise ValueError(f"arm, seed or protocol mismatch at {run}")
    item = {"status": audit["verdict"], "actual_seed": seed}
    if item["status"] == "PASS":
        speed = traj["summary"]["geomean_opt_vs_pytorch"]
        if not math.isfinite(speed) or speed <= 0 or audit["summary"]["geomean_opt_vs_pytorch"] != speed:
            raise ValueError(f"invalid PASS at {run}")
        item["speedup"] = speed
    return item


def arm_summary(root, task, mode):
    records = []
    for seed in SEEDS:
        if mode == "off":
            parent = root / "ablation" / task / f"seed{seed}" / "skill_off"
        elif mode == "on_stagnation":
            parent = root / "ablation_v9_stagnation" / task / "skill_on_stagnation" / f"seed{seed}"
        else:
            raise ValueError(mode)
        first = observation(parent / f"seed{seed}-a1", task, mode, seed)
        retry = observation(parent / f"seed{seed+1}-a2", task, mode, seed + 1)
        if retry["status"] != "missing" and first["status"] != "GENERATION_FAILED":
            raise ValueError(f"unpaired or unauthorized retry in {parent}")
        records.append({"planned_seed": seed, "first": first, "retry": retry})
    passed = [a["speedup"] for r in records for a in (r["first"], r["retry"]) if a["status"] == "PASS"]
    present = [r for r in records if r["first"]["status"] != "missing"]
    return {"records": records, "expected": len(records), "present": len(present),
            "first_pass": sum(r["first"]["status"] == "PASS" for r in records),
            "pass_with_retry": len(passed), "observed_mean": statistics.mean(passed) if passed else None,
            "sample_std": statistics.stdev(passed) if len(passed) > 1 else None}


def ablation(root, task):
    arms = {mode: arm_summary(root, task, mode) for mode in ("off", "on_stagnation")}
    pairs = []
    for a, b in zip(arms["off"]["records"], arms["on_stagnation"]["records"]):
        x, y = a["first"], b["first"]
        if x["status"] == y["status"] == "PASS" and x["actual_seed"] == y["actual_seed"]:
            pairs.append({"seed": x["actual_seed"], "ratio": y["speedup"] / x["speedup"]})
    return {**arms, "same_seed_pairs": pairs,
            "paired_geomean": statistics.geometric_mean(p["ratio"] for p in pairs) if pairs else None}


def replay(traj):
    """Evaluate eligibility before observing each round. Never infer counterfactual latency."""
    failures = Counter()
    eligible, injected, promotions = [], [], 0
    for row in traj["rounds"]:
        rid = row.get("regime_id")
        if row.get("skill_memory_injected"):
            injected.append(row["round"])
        if not rid or not row["attempts"]:
            continue
        if failures[rid] >= 2:
            eligible.append({"round": row["round"], "regime": rid})
        promoted = any(a.get("kept") for a in row["attempts"])
        promotions += int(promoted)
        failures[rid] = 0 if promoted else failures[rid] + 1
    # kept is necessary for promotion. Equality of the counts proves sufficiency here.
    if promotions != traj["cost_ledger"]["gate3_promoted"]:
        raise ValueError("ambiguous promotion history")
    return {"rounds": len(traj["rounds"]), "original_injections": injected, "eligible": eligible}


def audit(root=PILOT):
    histories, excluded = {}, {}
    for stage in ("track_a", "l3"):
        for f in sorted((root / stage).rglob("trajectory.json")):
            receipt = f.with_name("audit.json")
            status = read(receipt)["verdict"] if receipt.exists() else "NO_AUDIT"
            if status != "PASS":
                excluded[f.relative_to(root).as_posix()] = status
                continue
            trajectory = read(f)
            task = trajectory["plan"]["task_key"]
            if task in histories or trajectory["plan"]["skill_memory_mode"] != "on_stagnation":
                raise ValueError(f"unexpected Track A receipt {f}")
            histories[task] = replay(trajectory)
    if len(histories) != 10:
        raise ValueError("incomplete Track A history")
    return {"formal_performance_eligible": False,
            "ablation": {task: ablation(root, task) for task in ("silu_fp16_dev_v1", "softmax_v1")},
            "excluded": excluded, "replay": histories}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
