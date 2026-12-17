"""Small same-PCI Feedback-v2 versus G0 pairing; never a formal result."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def setup():
    here = Path(__file__).resolve()
    root = here.parents[1]
    sys.path.insert(0, str(here.parent / "src"))
    sys.path.insert(1, str(root))
    sys.path.insert(2, str(root / "runner"))
    sys.path.insert(3, os.environ.get("SHAPE_ROOT", "/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/reduce-sum-v2/shape-search"))
    return root


ROOT = setup()
from agent.generation import read  # noqa: E402
from agent.matrix_sweep import frozen  # noqa: E402
from agent.adaptive_development import paired  # noqa: E402
from agent.adaptive_scope import ScopedContainers  # noqa: E402
from agent.cooperative_cost import Ledger  # noqa: E402
from agent.source_scoring import receipt  # noqa: E402


TARGETS = {
    "layernorm_compat_v1": ("L02", [2048, 4096]),
    "matmul_v1": ("L02", [1024, 1024, 1024]),
}


def run(plan_path: Path, preflight_root: Path, out: Path):
    os.environ.setdefault("HLK_ADAPTIVE_TARGETS", json.dumps({
        "layernorm_compat_v1": ["L02", [2048, 4096]],
        "matmul_v1": ["L02", [1024, 1024, 1024]],
        "reduce_sum_v1": ["L01", [512, 4096]],
    }, separators=(",", ":")))
    plan = read(plan_path)
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for task, (shape, dims) in TARGETS.items():
        src = read(preflight_root / "run" / task / "feedback" / "result.json")
        case = next(c for c in plan["cases"] if c["task"] == task)
        row = {"task": task, "shape": shape, "dims": dims, "arm": "feedback",
               "model_requests": 0, "pci": "0000:86:00.0", "formal_performance_eligible": False,
               "source_hash": src.get("candidate_source_hash"),
               "semantic_contract_fingerprint": src.get("semantic_contract_fingerprint"),
               "execution_schedule_fingerprint": src.get("execution_schedule_fingerprint"),
               "candidate_id": src.get("candidate_id"), "started_at": time.time()}
        try:
            t, _ = frozen(Path(plan["source_registry"]["release_path"]), task)
            t.target = shape; t.g0 = case["g0"]; t.parent = t.store.load(t.g0)
            t.out = out / task; t.out.mkdir(parents=True, exist_ok=True)
            (t.out / "admissions").mkdir(exist_ok=True)
            t.pci = "0000:86:00.0"
            t.base = read(Path(case["g0_report"]))
            t.state["candidates"] = {
                case["g0"]: {"evaluation": receipt(Path(case["g0_report"]))},
                src["candidate_id"]: {"evaluation": src["evaluation"]},
            }
            ledger = Ledger(t.out / "cost.jsonl")
            with ScopedContainers(task, shape):
                pair = paired(t, t.out, "feedback-v2-vs-g0", case["g0"], src["candidate_id"], ledger)
            values = pair["summary"]["shapes"][shape]
            row.update(status="paired", pair=pair, speedup=values.get("speedup"),
                       reference_iqr=values.get("reference", {}).get("relative_iqr"),
                       candidate_iqr=values.get("candidate", {}).get("relative_iqr"),
                       device_graph_changed=True)
        except Exception as exc:
            row.update(status="pair_failed", failure_class="platform_or_controller",
                       error=f"{type(exc).__name__}: {str(exc)[:700]}")
        (out / f"{task}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        results.append(row)
        print(json.dumps({k: row.get(k) for k in ("task", "status", "speedup", "reference_iqr", "candidate_iqr", "failure_class")}, ensure_ascii=False), flush=True)
    summary = {"kind": "controller-v2-small-pair-preflight", "model_requests": 0,
               "pci": "0000:86:00.0", "formal_performance_eligible": False,
               "results": results, "full_experiment_started": False}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--preflight", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    return run(args.plan.resolve(), args.preflight.resolve(), args.out.resolve())


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2))
