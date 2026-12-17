"""Single-case blind/feedback preflight for rerun-01; never a formal result."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def run(root: Path, source_freeze: Path, arm: str, execute: bool):
    from agent.matrix_sweep import frozen, source
    from agent import cooperative_edit as edit
    from formal_adaptive04 import _apply_candidate
    from agent.generation import read

    plan = read(root / "offline-20261218" / "plan.json")
    case = next(c for c in plan["cases"] if c["task"] == "layernorm_compat_v1")
    t, _ = frozen(Path(plan["source_registry"]["release_path"]), case["task"])
    t.target = case["shape"]
    t.g0 = case["g0"]
    t.parent = t.store.load(t.g0)
    t.base = read(Path(case["g0_report"]))
    raw = source(t, t.g0)
    _, body = edit.core(raw)
    state = {"mode": "original", "body": body}
    response_path = source_freeze / "layernorm_compat_v1" / arm / "start-1" / "model" / "1" / "response.json"
    response = read(response_path)
    proposal = json.loads(response["choices"][0]["message"]["content"])
    result = {"task": case["task"], "shape": case["shape"], "arm": arm,
              "response": str(response_path), "model_requests": 0,
              "formal_performance_eligible": False, "frozen_evidence_unchanged": True}
    try:
        mutation = edit.edit(raw, case["task"], case["dims"], state, proposal)
        if mutation is None:
            raise ValueError("model proposal stopped")
        t.out = root / "preflight" / arm
        t.out.mkdir(parents=True, exist_ok=True)
        (t.out / "admissions").mkdir(exist_ok=True)
        t.state["candidates"] = {case["g0"]: {"evaluation": str(Path(case["g0_report"]))}}
        cid = _apply_candidate(t, t.g0, source(t, t.g0), mutation["source"], shape_spec=t.base["shape_spec"])
        result.update(candidate_binding="passed", candidate_id=cid, proposal_action=proposal.get("action"))
        if execute:
            from agent.adaptive_development import measure
            from agent.cooperative_cost import Ledger
            from agent import adaptive_scope as scope
            with scope.ScopedContainers(case["task"], case["shape"]):
                proof, report, graphs, package = measure(t, t.out / "candidate", "preflight", cid, Ledger(t.out / "cost.jsonl"))
            result.update(compile_verify_timing="passed", evaluation=proof, status=report.get("status"), device_package=str(package))
        else:
            result["compile_verify_timing"] = "not_run"
    except Exception as error:
        result.update(candidate_binding="model_rejected", failure_class="model_invalid_proposal_rejected_by_controller",
                      error=type(error).__name__ + ": " + str(error)[:500], compile_verify_timing="not_run")
    out = root / "preflight" / f"{arm}-result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("source_freeze", type=Path)
    parser.add_argument("arm", choices=("blind", "feedback"))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    run(args.root.resolve(), args.source_freeze.resolve(), args.arm, args.execute)
