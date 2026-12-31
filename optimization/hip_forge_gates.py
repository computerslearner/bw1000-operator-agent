"""Strict per-geometry decisions on independent BW1000 full-call timing windows."""
from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from agent.backend import comparison_summary
from optimization.hip_live_runner import admit_bw1000_compute_card
from optimization.shape_gates import assess_windows
from runner.contract import ROOT

LABELS = ("control-1", "control-2", "screen", "confirm-1", "confirm-2")
NOISE = 0.04


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _save(path, doc):
    with path.open("x", encoding="utf8") as stream:
        json.dump(doc, stream, sort_keys=True, indent=2, allow_nan=False)


def assess_individually(runs, targets):
    """Keep old group replay alongside strict decisions. Any missing window blocks deployment."""
    ids = tuple(targets)
    _require(ids and len(ids) == len(set(ids)), "ambiguous shape set")
    result = {"shapes": {sid: {"status": "unconfirmed"} for sid in ids}, "legacy": None}
    if len(runs) != 5:
        return result
    _require(tuple(r["label"] for r in runs) == LABELS, "window order")
    ids_hash = [r["report"]["sha256"] for r in runs]
    _require(all(ids_hash) and len(set(ids_hash)) == 5, "reused window")
    for sid in ids:
        if any(sid not in r["summary"]["shapes"] for r in runs):
            continue
        try:
            evidence = assess_windows(runs, [sid])
            row = evidence["shapes"][sid]
            iqr = max(r["summary"]["shapes"][sid][side]["relative_iqr"]
                      for r in runs for side in ("reference", "candidate"))
            drift = max(g["noise"] for g in evidence["gates"])
            threshold = max(0.03, 3 * drift)
            if iqr > NOISE or drift > NOISE:
                row["status"] = "unstable"
            row.update(aa_drift=drift, gate=threshold, max_iqr=iqr,
                       median=statistics.median(row["speedups"]))
            result["shapes"][sid] = row
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    if all(row["status"] != "unconfirmed" for row in result["shapes"].values()):
        result["legacy"] = assess_windows(runs, ids)
    return result


def _report(path):
    return json.loads(Path(path).read_bytes())


def _builds(items):
    return {tuple(row.get("shape", [row.get("N")])): row for row in items}


def bind_report(path, left, right, ids, *, pci, cpu, previous=None):
    """Recompute the summary from the 15 wall groups on both sides, never from a stored speedup."""
    r = _report(path)
    _require(r["experiment"] == "source-bundle" and r["status"] == "diagnostic_measured"
             and r["correctness"]["status"] == "provisional_pass" and r["stage"] == "complete"
             and r["timing"]["status"] == "diagnostic_measured"
             and r["primary_metric"] == "wall_group_mean_us" and r["cpu_affinity"] == [cpu]
             and r["device"]["pci_bus_id"] == pci and r["compile"]["status"] == "passed"
             and r["formal_performance_eligible"] is False, "invalid comparison identity")
    _require(len(r["input_reports"]) == len(r["compile"]["configurations"]) == 2, "missing comparison side")
    _require(set(r["shape_selection"]) == set(ids) and len(r["shape_selection"]) == len(ids),
             "wrong planned subset")
    _require(len(r["correctness"]["cases"]) == 2 * len(ids) and
             {(c["shape_id"], c["implementation"]) for c in r["correctness"]["cases"]
              if c["status"] == "provisional_pass"} == {(i, k) for i in ids for k in ("reference", "candidate")},
             "comparison coverage")
    for label in ("device_before", "device_after"):
        obs = r[label]
        _require(obs["status"] == "recorded" and obs["pci_bus_id"] == pci and obs["samples"],
                 "device observation unavailable")
        if label == "device_before":
            _require(all(s["gpu_busy_percent"] <= 10 and s["vram_total_bytes"]-s["vram_used_bytes"] >= 40 << 30
                         for s in obs["samples"]), "device contention before timing")
    now = datetime.fromisoformat(r["created_at"])
    if previous:
        _require(now > datetime.fromisoformat(previous["created_at"])
                 and r["run_id"] != previous["run_id"], "non-monotonic window")
    dims = {tuple(row["shape"]) for row in r["timing"]["shapes"]}
    for j, expected in enumerate((left, right)):
        ref = r["input_reports"][j]
        _require(ref["source_candidate_id"] == expected["candidate_id"]
                 and Path(ref["path"]).resolve() == Path(expected["report"]).resolve()
                 and ref["sha256"] == _sha(ref["path"]) == expected["report_sha256"],
                 "wrong evaluation report or source")
        source = _report(ref["path"])
        _require(source["source_candidate_id"] == ref["source_candidate_id"]
                 and source["source_manifest_sha256"] == ref["source_manifest_sha256"]
                 and source["status"] == "provisional_pass" and source["device"]["pci_bus_id"] == pci
                 and all(r[k] == source[k] for k in ("task_key", "inputs", "environment_id", "runner_hash",
                                                     "timing_protocol_id", "task_hash", "tolerance_record")),
                 "contract, timing, input or environment drift")
        expected_dims = {item["shape_id"]: tuple(item["values"]) for item in source["coverage"]}
        _require(set(r["full_shape_ids"]) == set(expected_dims)
                 and all(expected_dims[j["shape_id"]] == tuple(j["shape"]) and
                         j["primary_metric"] == "wall_group_mean_us" for j in r["timing"]["shapes"]),
                 "incorrect shape mapping or timer")
        initial = _builds(source["compile"]["shapes"])
        builds = r["compile"]["configurations"][j]["shapes"]
        compiled = _builds(builds)
        _require(set(compiled) == dims and len(builds) == len(dims)
                 and all(b["status"] == "passed" and b["launch_backend"] == "prepared"
                         and initial[shape]["launch_backend"] == "prepared"
                         and b["device_graph"]["graph_sha256"] == initial[shape]["device_graph"]["graph_sha256"]
                         and _sha(b["generated_source"]) == _sha(initial[shape]["generated_source"])
                         for shape, b in compiled.items()), "native executable source drift")
    return {"report": {"path": str(path), "sha256": _sha(path)}, "created_at": r["created_at"],
            "run_id": r["run_id"], "summary": comparison_summary({**r, "full_shape_ids": list(ids)})}


def admit(folder, index):
    folder.mkdir(parents=True, exist_ok=False)
    card, _ = admit_bw1000_compute_card(folder / "device-selection.json", preferred_card=index, samples=5)
    _require(card["runtime_index"] == index, "bound card unavailable")
    return card


def measure(engine, left, right, targets, folder, *, before_window=None):
    """Fresh process per window. Control, screen and both confirmations have disjoint receipts."""
    ids = sorted(targets)
    _require(ids and len(ids) == len(set(ids)), "ambiguous target")
    pci = engine.evaluator.bound_pci
    cpu, = engine.cpu_affinity
    card = admit(folder, engine.selected_card["runtime_index"])
    _require(card["pci_bus_id"] == pci and left["pci"] == right["pci"] == pci, "invalid PCI")
    _save(folder / "pair.json", {"left": left, "right": right, "ids": ids, "cpu": cpu, "pci": pci})
    runs = []
    for label in LABELS:
        if before_window:
            before_window(len(ids))
        trial = left if label.startswith("control") else right
        cmd = ["taskset", "-c", str(cpu), sys.executable, "-B", "-m", "runner.compare",
               "--experiment", "source-bundle", "--baseline-report", left["report"],
               "--candidate-report", trial["report"], "--shape-ids", *ids]
        proc = subprocess.run(cmd, env=engine.bound_env, cwd=ROOT, capture_output=True, text=True,
                              timeout=engine.evaluator.timeout_seconds, check=False)
        (folder / (label + ".log")).write_text(proc.stdout + "\n" + proc.stderr, encoding="utf8")
        if proc.returncode:
            raise RuntimeError(f"comparison failed in {folder}/{label}.log")
        info = json.loads(proc.stdout.strip().splitlines()[-1])
        path = Path(info["report"]).resolve()
        _require(path.is_relative_to(ROOT / "reports/comparisons"), "external comparison path")
        window = bind_report(path, left, trial, ids, pci=pci, cpu=cpu, previous=runs[-1] if runs else None)
        runs.append({"label": label, **window})
        _save(folder / (label + ".json"), runs[-1])
        if label == "control-2":
            _save(folder / "frozen-gates.json", control_thresholds(runs, ids))
    _save(folder / "five_windows.json", runs)
    result = assess_individually(runs, ids)
    _save(folder / "decision.json", result)
    return result


def control_thresholds(runs, ids):
    _require(tuple(r["label"] for r in runs) == LABELS[:2], "expected two control windows")
    result = {}
    for sid in ids:
        aa = [r["summary"]["shapes"][sid] for r in runs]
        drift = max(max(item["speedup"], 1 / item["speedup"]) - 1 for item in aa)
        noise = max(s[k]["relative_iqr"] for s in aa for k in ("reference", "candidate"))
        result[sid] = {"aa_drift": drift, "gate": max(0.03, 3 * drift),
                       "stable": noise <= NOISE and drift <= NOISE}
    return result


def replay(folder):
    """Re-read durable side reports. Refuse summary-only or mismatched observations."""
    pair = _report(folder / "pair.json")
    runs = []
    for label in LABELS:
        side = _report(folder / (label + ".json"))
        trial = pair["left"] if label.startswith("control") else pair["right"]
        verified = bind_report(side["report"]["path"], pair["left"], trial, pair["ids"],
                               pci=pair["pci"], cpu=pair["cpu"], previous=runs[-1] if runs else None)
        _require(side == {"label": label, **verified}, "comparison window changed")
        runs.append(side)
    _require(runs == _report(folder / "five_windows.json"), "changed windows")
    _require(control_thresholds(runs[:2], pair["ids"]) == _report(folder / "frozen-gates.json"),
             "changed control gates")
    result = assess_individually(runs, pair["ids"])
    _require(result == _report(folder / "decision.json"), "decision drift")
    return result
