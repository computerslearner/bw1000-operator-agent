"""Isolated per-shape ReduceSum search from a quality-checked v2 model baseline."""
import argparse
import json
import time
from pathlib import Path

from agent.source_scoring import bound, pair, receipt, stage
from optimization.candidates import CandidateStore
from optimization.device_worker import compile_package
from optimization.isolation import IMAGE
from optimization.jobs import device_slot
from optimization.reduce_variants import ADAPTIVE, MENU, ROW_GROUPS, TALL, WIDE, materialize
from optimization.reduce_program import PROGRAMS
from optimization import reduce_schedule
from optimization.shape_gates import assess_windows, update
from runner.contract import ROOT
from runner.device import verify_assigned_device
from runner.process import save
from runner.reduce_quality import validate_quality, verify_package


def read(path):
    return json.loads(Path(path).read_bytes())


def profile_index(baseline):
    profiles = {}
    dims = {r["shape_id"]: r["shape"] for r in baseline["timing"]["shapes"]}
    for path in sorted((ROOT / "reports/profiles").glob("*/feedback.json")):
        f = read(path)
        if f["source_candidate_id"] != baseline["source_candidate_id"]:
            continue
        metadata = read(path.with_name("metadata.json"))
        if metadata.get("launch_binding") != baseline.get("launch_binding"):
            continue
        if metadata["baseline_report"] != str(ROOT / "reports/evaluations" / baseline["run_id"] / "report.json"):
            continue
        bound({"path": metadata["baseline_report"], "sha256": metadata["baseline_sha256"]})
        if metadata["analysis"]["feedback"] != receipt(path):
            raise ValueError("profile feedback changed")
        k = f["shape_id"]
        if (f["device"] != baseline["device"] or f["shape"] != dims[k]
                or any(f[key] != baseline[key] for key in ("source_hash", "task_hash", "environment_id"))):
            raise ValueError("incompatible profile")
        profiles[k] = receipt(path)
    if set(profiles) != set(dims) or len(dims) != 10:
        raise ValueError("expected ten baseline profiles")
    return profiles


def shape_facts(base, row, profile, evidence):
    """Expose end-to-end targets separately from measured kernel time."""
    import math
    m, n = row["shape"]
    if (profile["shape_id"] != row["shape_id"] or profile["shape"] != [m, n]
            or profile["source_candidate_id"] != base["source_candidate_id"]
            or profile["device"] != base["device"]):
        raise ValueError("unbound profile")
    wall, reference = (row[k]["wall_group_mean_us"]["median_us"] for k in ("candidate", "reference"))
    if not all(math.isfinite(t) and t > 0 for t in (wall, reference)):
        raise ValueError("invalid full-call timing")
    obs = {o["name"]: o["value"] for o in profile["observations"] if o["name"] != "inter_kernel_gap_us"}
    target = min(wall, reference) / 1.5
    return {"shape": [m, n], "device": profile["device"]["name"], "evidence": evidence["sha256"],
            "launcher": (base.get("launch_binding") or {}).get("backend", "ctypes"),
            "wall_us": wall, "pytorch_us": reference, "dual_target_us": round(target, 5),
            "required_logical_GBps": round((2*m*n + 4*m) / target / 1000, 2), "observations": obs}


def check_baseline(record):
    base = read(bound(record["timed"]))
    pkg = read(bound(record["package"]))
    quality = record["quality"]
    main = read(bound(record["check"]))
    supplemental = read(bound({"path": quality["report"], "sha256": quality["sha256"]}))
    bound(record["shape_spec"])
    generation = read(bound(record["generation"]))
    validation = read(bound(record["validation"]))
    delivery = read(bound(record["delivery"]))
    if (generation["origin"] != "model" or generation["status"] != "provisional_pass"
            or generation["delivery_receipt"] != record["delivery"]
            or generation["independent_validation"] != record["validation"]
            or generation["candidate"] != validation["candidate"]
            or generation["candidate"] != delivery["candidate"]
            or not delivery["independent_generated_deliverable"]
            or not validation["passed"] or validation["pci"] != record["pci"]
            or list(validation["source_hashes"].values()) != [record["source_sha256"]]):
        raise ValueError("incompatible generation or source receipt")
    binding = record.get("launch_binding")
    if (not validate_quality(supplemental, record["package"]["sha256"], record["pci"], pkg["cases"],
                             launch_binding=binding)
            or quality.get("launch_binding") != binding
            or not quality["passed"] or quality["image"] != IMAGE or quality["candidate"] != record["candidate"]
            or base["device"]["pci_bus_id"] != record["pci"]):
        raise ValueError("invalid quality receipt")
    for r in (main, base):
        if (r.get("launch_binding") != binding
                or r["source_candidate_id"] != record["candidate"] or r["source_hash"] != record["source_sha256"]
                or r["device_packages"][record["candidate"]] != record["package"]["sha256"]
                or r["status"] != "provisional_pass" or r["inputs"] != base["inputs"]
                or len(r["correctness"]["cases"]) != 26 or r["scoring_image"] != IMAGE
                or r["device"] != base["device"] or r["task_key"] != "reduce_sum_v1"):
            raise ValueError("invalid main evaluation")
    return base, pkg


def collect_profiles(start, work):
    """Gather one real profile per baseline shape in an admitted process."""
    m = read(start)
    base, _ = check_baseline(m)
    if verify_assigned_device()["pci_bus_id"] != m["pci"]:
        raise ValueError("profile PCI changed")
    state = {"started": time.time(), "spec": {"baseline": m["timed"],
             "limits": {"wall": 1200}, "cpu_affinity": [16]}}
    for row in base["timing"]["shapes"]:
        key = row["shape_id"]
        with device_slot(wait_seconds=60) as slot:
            path, _ = stage(state, work, key, "runner.profile",
                            ["--baseline-report", str(bound(m["timed"])), "--shape-id", key,
                             "--implementation", "candidate"], [m["candidate"]], slot)
        facts = read(path.parent / "feedback.json")
        if facts["shape_id"] != key or facts["source_candidate_id"] != m["candidate"]:
            raise ValueError("profile does not cover the requested candidate and shape")
    save(work / "index.json", profile_index(base))


def validate_graph(source, child, choices, wide=None):
    keys = {f"{TALL[s][0]}x{TALL[s][1]}": s for s in choices}
    wide = wide or {}
    keys.update({f"{WIDE[s][0]}x{WIDE[s][1]}": s for s in wide})
    if set(source) != set(child) or {k for k in source if source[k] != child[k]} != set(keys):
        raise ValueError("unexpected changed device graphs")
    result = {}
    for key, shape in keys.items():
        if wide.get(shape) in ROW_GROUPS:
            rows, lanes = ROW_GROUPS[wide[shape]], 128
        elif wide.get(shape) in ADAPTIVE:
            rows, lanes = 1, ADAPTIVE[wide[shape]]
        elif wide.get(shape) in PROGRAMS:
            rows, lanes = 1, PROGRAMS[wide[shape]][2]
        elif shape == "L04" and wide[shape].startswith("stream_"):
            layout, _ = reduce_schedule.decode(wide[shape])
            rows, lanes = 1, reduce_schedule.THREADS[layout]
        else:
            rows, lanes = (1, MENU[wide[shape]][2]) if shape in wide else choices[shape]
        m, _ = WIDE[shape] if shape in wide else TALL[shape]
        call, = child[key]["graph"]["calls"]
        if call["grid"] != [m // rows, 1, 1] or call["block"] != [rows*lanes, 1, 1]:
            raise ValueError("unexpected row launch")
        result[shape] = call
    return result


def compare(state, work, base, child, targets, slot):
    runs = []
    for name in ("control-1", "control-2", "screen", "confirm-1", "confirm-2"):
        right = base if name.startswith("control") else child
        ref, summary = pair(state, work, name, base, right, slot)
        report = read(bound(ref))
        baseline = read(bound(state["spec"]["baseline"]))
        if (report["cpu_affinity"] != [16] or report["scoring_image"] != IMAGE
                or any(report[k] != baseline[k] for k in ("device", "inputs", "task_hash", "timing_protocol_id"))
                or [r["source_candidate_id"] for r in report["input_reports"]] != [base, right]):
            raise ValueError("pair provenance mismatch")
        runs.append({"label": name, "report": ref, "summary": summary})
    result = assess_windows(runs, targets)
    save(work / "windows.json", {"base": base, "child": child, "runs": runs, "decision": result})
    return result


def evaluate(state, work, original, choices, slot, *, wide=None, inherited=None, before_score=None):
    work.mkdir(parents=True, exist_ok=True)
    baseline = read(bound(state["spec"]["baseline"]))
    store = CandidateStore()
    candidate = materialize(store, store.load(baseline["source_candidate_id"]), baseline["shape_spec"],
                            choices, wide=wide, verified_hash=baseline["source_hash"])
    cid = candidate.id
    pkg = compile_package(work / "compile", candidate, baseline, 240, slot)
    cases = read(pkg)["cases"]
    if before_score is not None:
        before_score(cases, pkg)
    changes = validate_graph(original["cases"], cases, choices, wide)
    if inherited is not None:
        validate_graph(inherited["cases"], cases, {}, wide)
    save(work / "changes.json", {"candidate": cid, "choices": choices, "wide": wide,
                                  "launches": changes, "package": receipt(pkg)})
    if wide and wide.get("L04", "").startswith("stream_"):
        from analysis.device_resources import bound_package
        from optimization.reduce_parity import verify
        _, parent_pkg, _ = bound_package(baseline)
        parity = verify(work / "parity", parent_pkg, pkg, baseline, slot)
        if not parity["passed"]:
            return None
    args = ["--task", "reduce_sum_v1", "--scope", "all", "--candidate-id", cid]
    for key, value in baseline["plan"].items():
        args.extend(["--"+key, str(value)])
    quality = verify_package(work / "supplement", pkg, baseline["device"]["pci_bus_id"], slot,
                             launch_binding=baseline.get("launch_binding"))
    for label in ("check", "timed"):
        path, data = stage(state, work, label, "runner.evaluate",
                           args + (["--check-only"] if label == "check" else []), [cid], slot)
        if (data["device_packages"][cid] != quality["package"] or data["source_candidate_id"] != cid
                or data["inputs"] != baseline["inputs"] or data["device"] != baseline["device"]
                or data["scoring_image"] != IMAGE or data["task_hash"] != baseline["task_hash"]):
            raise ValueError("candidate evaluation mismatch")
        if data["status"] != "provisional_pass" or not quality["passed"] or len(data["correctness"]["cases"]) != 26:
            return None
    state["candidates"][cid] = {"evaluation": receipt(path)}
    return cid


def search(start, out, grid, *, model_order=False):
    m = read(start)
    base, package = check_baseline(m)
    if verify_assigned_device()["pci_bus_id"] != m["pci"]:
        raise ValueError("baseline PCI changed")
    g0 = m["candidate"]
    profiles = profile_index(base)
    out.mkdir(parents=True, exist_ok=True)
    pool = {"g0": g0, "best": {k: g0 for k in profiles}}
    state = {"started": time.time(), "spec": {"baseline": m["timed"], "cpu_affinity": [16],
             "limits": {"wall": 5400}}, "candidates": {g0: {"evaluation": m["timed"]}}}
    config = ROOT / "configs/source_optimization.json"
    plan = {"baseline": receipt(start), "profiles": profiles, "grid": [list(x) for x in grid],
            "image": IMAGE, "targets": sorted(TALL), "model_order": model_order,
            "config": receipt(config), "model_limit": len(grid)-1 if model_order else 0}
    if (out / "plan.json").exists():
        if (read(out / "plan.json") != plan or any(out.glob("rows-*")) or (out / "result.json").exists()):
            raise ValueError("changed plan or device work already started")
        state["started"] = (out / "plan.json").stat().st_mtime
    else:
        save(out / "plan.json", plan)
    facts = {}
    for r in base["timing"]["shapes"]:
        k = r["shape_id"]
        if k in TALL:
            profile = read(bound(profiles[k]))
            if tuple(r["shape"]) != TALL[k]:
                raise ValueError("unexpected tall shape")
            facts[k] = shape_facts(base, r, profile, profiles[k])
    history, remaining = [], list(grid)
    deadline = time.monotonic() + 5400 - (time.time() - state["started"])
    while remaining:
        rows, lanes = remaining[0]
        if model_order and len(remaining) > 1:
            from agent.reduce_planner import order_one
            rows, lanes = order_one(out / f"turn-{len(history)+1}", read(config), remaining, facts,
                                    history, {k: pool["best"][k] for k in TALL}, deadline)
        remaining.remove((rows, lanes))
        event = {"rows": rows, "lanes": lanes}
        history.append(event)
        w = out / f"rows-{rows}-lanes-{lanes}"
        with device_slot(wait_seconds=60) as slot:
            cid = evaluate(state, w, package, dict.fromkeys(TALL, (rows, lanes)), slot)
            if cid is None:
                event["status"] = "quality_failed"
                print("quality rejection", rows, lanes, flush=True)
                continue
            result = compare(state, w / "g0", g0, cid, TALL, slot)
            current = {pool["best"][s] for s in TALL if result["shapes"][s]["status"] == "gain"} - {g0}
            others = {v: compare(state, w / v, v, cid, TALL, slot) for v in sorted(current)}
            pool = update(pool, cid, result, others)
            event.update(candidate=cid, measured=result, versus_current=others)
            save(w / "pool.json", pool)
            print(rows, lanes, cid[:12], result["shapes"], flush=True)
    save(out / "result.json", {"pool": pool, "state": state, "history": history, "formal_performance_eligible": False})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("start", type=Path)
    cli.add_argument("out", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--model-order", action="store_true")
    mode.add_argument("--profiles-only", action="store_true")
    args = cli.parse_args()
    if args.profiles_only:
        collect_profiles(args.start.resolve(), args.out.resolve())
    else:
        search(args.start.resolve(), args.out.resolve(), [(2, 128), (2, 64), (4, 64)], model_order=args.model_order)
