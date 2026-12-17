"""Versioned formal freeze runner for the three adaptive-04 registered shapes.

The existing study modules define the arm and statistical semantics for the original
five-target cohort.  This entry point keeps those semantics while binding them to the
three targets that were actually frozen by adaptive-04.  ``prepare`` is offline and
must pass before ``run`` can enter device admission.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import time
from pathlib import Path


ARMS = ("fixed", "menu", "blind", "feedback")
EXPECTED_TASKS = {
    "layernorm_compat_v1": ("L02", (2048, 4096)),
    "matmul_v1": ("L02", (1024, 1024, 1024)),
    "reduce_sum_v1": ("L01", (512, 4096)),
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok: bool, message: str):
    if not ok:
        raise ValueError(message)


def _candidate_rows(root: Path):
    summary = read(root / "adaptive-04" / "adaptive04-summary.json")
    rows = {}
    for row in summary.get("rows", []):
        rows.setdefault(row["task"], {})[row["candidate"]] = row
    return summary, rows


def _protocol_hashes(root: Path, config: dict):
    paths = [
        Path("agent/study_starts.py"),
        Path("agent/study_search.py"),
        Path("analysis/study_results.py"),
        Path("agent/adaptive_development.py"),
        Path("agent/adaptive_policy.py"),
        Path("agent/cooperative_edit.py"),
        Path("optimization/exploration_policy.py"),
    ]
    result = {}
    for path in paths:
        project_root = Path(os.environ.get("FORMAL_PROJECT_ROOT", Path.cwd())).resolve()
        full = project_root / path
        if not full.is_file() and path.parts and path.parts[0] == "agent":
            alt_root = os.environ.get("FORMAL_ADAPTIVE_MODULE_ROOT")
            if alt_root:
                alt = Path(alt_root).resolve() / path.name
                if alt.is_file():
                    full = alt
        require(full.is_file(), f"missing protocol source: {path}")
        result[str(path)] = {"path": str(full), "sha256": file_sha256(full)}
    return result


def offline(config_path: Path, evidence_root: Path, out: Path):
    config = read(config_path)
    require(config.get("schema_version") == 1, "unsupported formal config schema")
    require(tuple(config.get("arms", ())) == ARMS, "formal arms drift")
    env = config["environment"]
    registry = env["target_registry"]
    require(sha256_bytes(canonical(registry).encode()) == env["target_registry_sha256"],
            "target registry canonical hash mismatch")
    require(env["pci_bus_id"] == "0000:86:00.0", "unexpected frozen PCI")
    require(env["scoring_image"].startswith("sha256:"), "scoring image must be digest pinned")
    require(config["dataset"]["hidden_holdout_present"] is False, "hidden holdout cannot be asserted")
    require(config["dataset"]["mentor_sealed_set_present"] is False, "sealed set cannot be asserted")
    cases = config["cases"]
    require(len(cases) == 3, "formal adaptive-04 must contain exactly three cases")
    seen = set()
    summary, candidate_rows = _candidate_rows(evidence_root)
    require(summary["model_requests"] == 0, "adaptive-04 source must be zero-request frozen evidence")
    for case in cases:
        task, shape, dims = case["task"], case["shape"], tuple(case["dims"])
        require((shape, dims) == EXPECTED_TASKS[task], f"target contract mismatch: {task}/{shape}")
        require(task not in seen, f"duplicate formal task: {task}")
        seen.add(task)
        require(registry[task] == [shape, list(dims)], f"registry mismatch: {task}")
        require(case["g0"], f"missing G0: {task}")
        if task == "reduce_sum_v1":
            require(not case["retained_candidates"], "ReduceSum must retain G0 after no-new-request review")
        else:
            require(case["retained_candidates"], f"missing retained candidate: {task}")
            rows = candidate_rows.get(task, {})
            for cid in case["retained_candidates"]:
                require(cid in rows, f"candidate absent from adaptive-04 summary: {task}/{cid}")
                require(rows[cid]["correctness"] == "provisional_pass" and rows[cid]["qualifies"],
                        f"candidate not qualified: {task}/{cid}")
                require(rows[cid]["pci"] == env["pci_bus_id"], f"candidate PCI mismatch: {task}/{cid}")
                require(case["candidate_source_hashes"][cid] == rows[cid]["source_hash"],
                        f"candidate source hash mismatch: {task}/{cid}")
                require(case["candidate_device_package_sha256"][cid] == rows[cid]["device_package_sha256"],
                        f"candidate package hash mismatch: {task}/{cid}")
    require(seen == set(EXPECTED_TASKS), "formal case coverage mismatch")
    budget = config["budget"]
    require(budget["starts_per_case"] == 3 and budget["rounds_per_arm"] == 3,
            "formal round/start budget drift")
    require(sum(budget["max_model_requests"].values()) == budget["max_total_model_requests"],
            "model budget does not add up")
    hashes = _protocol_hashes(evidence_root, config)
    source_registry_sha256 = sha256_bytes(canonical(config["source_registry"]).encode())
    plan = {
        "experiment_id": config["experiment_id"],
        "config": {"path": str(config_path.resolve()), "sha256": file_sha256(config_path)},
        "protocol_sources": hashes,
        "cases": cases,
        "source_registry": config["source_registry"],
        "source_registry_sha256": source_registry_sha256,
        "arms": list(ARMS),
        "environment": env,
        "budget": budget,
        "quality": config["quality"],
        "dataset": config["dataset"],
        "frozen_at": time.time(),
        "next_experiment_started": False,
        "production_changed": False,
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "passed": True,
        "stage": "offline_config_gate",
        "plan": str((out / "plan.json").resolve()),
        "plan_sha256": file_sha256(out / "plan.json"),
        "checks": {
            "arms": list(ARMS),
            "case_count": len(cases),
            "registered_shapes": [f"{c['task']}:{c['shape']}:{'x'.join(map(str, c['dims']))}" for c in cases],
            "candidate_eligibility": True,
            "budget_within_bound": True,
            "canonical_registry_hash": env["target_registry_sha256"],
            "fixed_pci": env["pci_bus_id"],
            "image_digest": env["scoring_image"],
            "source_registry_sha256": source_registry_sha256,
            "hidden_holdout": False,
            "mentor_sealed_set": False,
        },
        "limitations": [
            "Only visible legal development inputs are available; no independent blind/holdout set.",
            "MatMul has two source-distinct correct retained candidates; its third independent start is process-level replay of the frozen parent and is reported as such.",
            "ReduceSum has no retained algorithm candidate after the registered no-new-request review; all arms remain a G0 control and cannot show a feedback gain.",
        ],
        "model_requests": 0,
        "device_runs": 0,
        "formal_performance_eligible": False,
        "source_registry_sha256": source_registry_sha256,
    }
    (out / "offline.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def _model_config(config):
    return {
        "max_tokens_first": 1536,
        "max_tokens_second": 1536,
        "thinking_token_budget": 384,
        "temperature": 0.7,
    }


def _trial(release, case, seed, folder, device):
    from agent.matrix_sweep import frozen
    from agent.generation import read as aread
    t, entry = frozen(release, case["task"])
    t.target = case["shape"]
    t.out = folder
    t.pci = device["pci_bus_id"]
    t.g0 = seed
    t.parent = t.store.load(seed)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "admissions").mkdir(exist_ok=True)
    t.base = None
    t.state["started"] = time.time()
    t.state["spec"]["limits"]["wall"] = 7200
    t.state["candidates"] = {}
    return t, entry


def _measure_once(t, cid, label, work, ledger):
    from agent.adaptive_development import measure
    proof, report, graphs, package = measure(t, work, label, cid, ledger)
    t.state["candidates"][cid] = {"evaluation": proof}
    return proof, report, graphs, package


def _apply_candidate(t, parent, source_text, candidate_text, *, shape_spec=None):
    """Call old/new study adapters while preserving the bound target shape."""
    from agent.study_search import apply
    expected = shape_spec if shape_spec is not None else t.base.get("shape_spec")
    if expected is None or t.base.get("shape_spec") != expected:
        raise ValueError("controller_source_candidate_binding: shape_spec mismatch")
    if "shape_spec" in inspect.signature(apply).parameters:
        value = apply(t, parent, source_text, candidate_text, shape_spec=expected)
    else:
        value = apply(t, parent, source_text, candidate_text)
    return getattr(value, "id", value)


def _run_model_arm(t, case, arm, seed, work, cfg, ledger):
    """Run three bounded source rounds; blind receives no timing feedback."""
    from agent import adaptive_policy as policy, cooperative_edit as edit
    from agent.adaptive_development import ask, hardware, measure, paired
    from agent.matrix_sweep import source
    from agent.study_search import apply
    from agent.generation import read as aread
    parent = seed
    raw = source(t, parent)
    try:
        _, body = edit.core(raw)
        state = {"mode": "original", "body": body}
    except ValueError:
        state = {"mode": "canonical", "body": ""}
    history = []
    seen_sources = {policy.source_key(raw, {"formal": True}, case["task"], case["shape"], case["dims"])}
    rows = []
    for number in (1, 2, 3):
        turn = work / str(number)
        turn.mkdir(parents=True, exist_ok=True)
        row = {"round": number, "arm": arm, "parent": parent, "phase": "parse", "model_calls": 1}
        try:
            pkg = next(p for p in __import__("optimization.device_worker", fromlist=["CACHE"]).CACHE.glob("*/" + parent + ".json"))
            facts, _ = hardware(t, parent, pkg, turn, ledger)
            visible_history = history if arm == "feedback" else []
            payload = policy.payload(case["task"], case["shape"], case["dims"], raw, state, parent, facts, visible_history)
            payload["formal_arm"] = arm
            payload["round_budget"] = 3
            proposal = ask(turn, payload, cfg, number)
            row.update(proposal)
            mutation = edit.edit(raw, case["task"], case["dims"], state, proposal)
            if mutation is None:
                row["phase"] = "stop"
            else:
                row["mutation"] = {k: v for k, v in mutation.items() if k != "source"}
                source_key = policy.source_key(mutation["source"], {"formal": True}, case["task"], case["shape"], case["dims"])
                row["source_key"] = source_key
                if source_key in seen_sources:
                    row.update(phase="source_duplicate", duplicate_of=source_key)
                else:
                    cid = _apply_candidate(t, parent, source(t, parent), mutation["source"],
                                           shape_spec=t.base["shape_spec"])
                    row["candidate"] = cid
                    proof, report, graphs, package = measure(t, turn, "candidate", cid, ledger)
                    row["evaluation"] = proof
                    if report["status"] != "provisional_pass":
                        row.update(phase="correctness", error="full correctness failed")
                    else:
                        trial = paired(t, turn, "vs-parent", parent, cid, ledger)
                        values = trial["summary"]["shapes"][case["shape"]]
                        row.update(phase="timed", pair=trial, metrics={"wall_vs_parent": values["speedup"]},
                                   iqr=max(values[k]["relative_iqr"] for k in ("reference", "candidate")))
                        seen_sources.add(source_key)
                        if values["speedup"] >= 1.03 and row["iqr"] <= 0.1:
                            parent = cid
                            raw = source(t, parent)
                            state = {"mode": mutation["mode"], "body": mutation["body"]}
                            row["selected"] = True
                        else:
                            row["selected"] = False
        except Exception as exc:
            row.update(phase="controller_or_platform_error", error=type(exc).__name__ + ": " + str(exc)[:350])
        (turn / "turn.json").write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        rows.append(row)
        history.append(row)
        if row.get("phase") == "stop":
            break
    return parent, rows


def _run_static_arm(t, case, arm, seed, retained, start_index, work, ledger):
    from agent.adaptive_development import measure
    selected = seed
    if arm == "menu" and retained:
        selected = retained[(start_index - 1) % len(retained)]
    row = {"arm": arm, "start": start_index, "seed": seed, "selected": selected,
           "model_calls": 0, "phase": "frozen_control"}
    if selected != seed:
        try:
            proof, report, graphs, package = measure(t, work, "frozen-menu", selected, ledger)
            t.state["candidates"][selected] = {"evaluation": proof}
            row.update(evaluation=proof, correctness=report["status"], graph=graphs)
        except Exception as exc:
            row.update(phase="platform_or_compile_error", error=type(exc).__name__ + ": " + str(exc)[:350])
    return selected, row


def _independent_summary(t, work, left, right, ledger):
    from agent.adaptive_development import independent
    try:
        result = independent(t, work, left, right, ledger)
        shape = t.target
        gate = result["decision"]["shapes"][shape]
        return {"status": gate["status"], "decision": result["decision"], "runs": result["runs"]}
    except Exception as exc:
        return {"status": "platform_or_controller_error", "error": type(exc).__name__ + ": " + str(exc)[:350]}


def run_experiment(plan_root: Path):
    """Execute the frozen three-case cohort after the offline gate."""
    from agent.generation import read as aread
    from agent import adaptive_scope as scope
    from agent.adaptive_development import measure
    from agent.cooperative_cost import Ledger
    from agent.matrix_sweep import frozen
    from agent.source_scoring import bound
    from agent.v2_suite import admitted
    from runner.device import verify_assigned_device
    plan = aread(plan_root / "plan.json")
    offline_result = aread(plan_root / "offline.json")
    require(offline_result["passed"], "offline gate did not pass")
    device = verify_assigned_device()
    require(device["pci_bus_id"] == plan["environment"]["pci_bus_id"], "frozen PCI changed")
    (plan_root / "device.json").write_text(json.dumps(device, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ledger = Ledger(plan_root / "cost.jsonl")
    total = {"model_requests": 0, "device_runs": 0, "cases": []}
    release = Path(plan["source_registry"]["release_path"])
    require(release.is_file(), "release registry is unavailable on the execution host")
    with ledger.instrument():
        for case in plan["cases"]:
            task = case["task"]
            case_out = plan_root / task
            case_out.mkdir(exist_ok=True)
            case_row = {"task": task, "shape": case["shape"], "dims": case["dims"], "arms": {}, "failures": []}
            starts = [case["g0"]]
            starts += (case["retained_candidates"][:2] if case["retained_candidates"] else [case["g0"], case["g0"]])
            starts = starts[:3]
            for arm in ARMS:
                arm_rows = []
                for index, seed in enumerate(starts, 1):
                    folder = case_out / arm / f"start-{index}"
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / "admissions").mkdir(exist_ok=True)
                    t, entry = _trial(release, case, seed, folder, device)
                    cfg = _model_config(plan)
                    with scope.ScopedContainers(task, case["shape"]), ledger.span("formal_start", task=task, arm=arm, start=index):
                        # Every start is independently re-bound to the same physical PCI.
                        g0_report_path = Path(case["g0_report"])
                        require(g0_report_path.is_file(), f"G0 report unavailable: {task}/{index}")
                        g0_report_seed = aread(g0_report_path)
                        t.base = g0_report_seed
                        t.state["candidates"] = {case["g0"]: {"evaluation": str(g0_report_path)}}
                        g0_proof, g0_report, g0_graphs, g0_pkg = _measure_once(t, case["g0"], "G0", folder / "g0", ledger)
                        t.base = g0_report
                        seed_proof, seed_report, seed_graphs, seed_pkg = _measure_once(t, seed, "seed", folder / "seed", ledger)
                        t.state["spec"]["baseline"] = seed_proof
                        t.base = seed_report
                        if case["frozen_strong_reference"]:
                            f_proof, f_report, f_graphs, f_pkg = _measure_once(t, case["frozen_strong_reference"], "F", folder / "F", ledger)
                        if arm in ("fixed", "menu"):
                            selected, row = _run_static_arm(t, case, arm, seed, case["retained_candidates"], index, folder / "static", ledger)
                            model_rows = [row]
                        else:
                            if task == "reduce_sum_v1":
                                selected, model_rows = seed, [{"arm": arm, "start": index, "seed": seed, "selected": seed, "model_calls": 0, "phase": "registered_no_new_mechanism"}]
                            else:
                                selected, model_rows = _run_model_arm(t, case, arm, seed, folder / "model", cfg, ledger)
                        pair = _independent_summary(t, folder / "independent", case["g0"], selected, ledger)
                        item = {"start": index, "seed": seed, "selected": selected, "model": model_rows,
                                "g0_report": g0_proof, "seed_report": seed_proof,
                                "f_report": f_proof if case["frozen_strong_reference"] else None,
                                "pair_vs_g0": pair, "device": device, "pci": device["pci_bus_id"]}
                        arm_rows.append(item)
                        total["device_runs"] += 1
                        total["model_requests"] += sum(r.get("model_calls", 0) for r in model_rows)
                case_row["arms"][arm] = arm_rows
            total["cases"].append(case_row)
            (case_out / "result.json").write_text(json.dumps(case_row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "experiment_id": plan["experiment_id"], "status": "completed", "device": device,
        "cases": total["cases"], "model_requests": total["model_requests"],
        "device_runs": total["device_runs"], "formal_performance_eligible": False,
        "hidden_holdout": False, "production_changed": False,
        "next_experiment_started": False,
    }
    (plan_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--config", type=Path, default=Path("configs/formal_adaptive04.json"))
    parser.add_argument("--evidence-root", type=Path,
                        default=Path("流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/all_v2"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        print(json.dumps(offline(args.config.resolve(), args.evidence_root.resolve(), args.out.resolve()), ensure_ascii=False, indent=2))
        return
    result = run_experiment(args.out.resolve())
    print(json.dumps({k: result[k] for k in ("status", "model_requests", "device_runs", "formal_performance_eligible")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
