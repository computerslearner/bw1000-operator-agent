"""One profiled development shape, shared with the common generation cost."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import time

from agent.hip_forge_generation import digest, save
from agent.hip_forge_runtime import read, require, sha
from optimization.hip_geometry_routing import graph_map
from optimization.hip_isa_pmc import _parse_float, _parse_pmc_blocks, parse_hipprof_triple_pmc
from optimization.hip_live_runner import _logical_io_bytes
from runner.contract import ROOT


def worker(path):
    import torch
    from optimization.candidates import CandidateStore
    from runner.compiler import build_shapes
    from runner.device import verify_assigned_device
    from runner.task_registry import get_task_adapter

    req = read(path)
    ref = req["receipt"]
    require(verify_assigned_device()["pci_bus_id"] == ref["pci"] and sha(ref["report"]) == ref["report_sha256"],
            "profile device or report mismatch")
    report = read(ref["report"])
    key, sid = report["task_key"], req["shape_id"]
    task = get_task_adapter(key).task
    rec = next(v for v in report["inputs"]["cases"].values()
               if v.get("shape_id") == sid and v.get("pattern") == "uniform")
    require(sha(rec["file"]) == rec["file_sha256"], "profile input changed")
    inputs = torch.load(rec["file"], map_location="cpu", weights_only=True)
    tensors = tuple(inputs[k].to("cuda") for k in task.input_names)
    result = torch.empty(task.output_shape(tensors), dtype=getattr(torch, task.output_dtype), device="cuda")
    bundle = CandidateStore().load(ref["candidate_id"], task_key=key, task_hash=report["task_hash"])
    source = bundle.materialize(path.parent / "bundle")
    shape = task.shape_key(rec)
    functions, records = build_shapes(source, [shape], {"block": 256, "threads": 128},
                                       path.parent / "build", source_root=source.parent)
    graph = graph_map(report)[sid]
    require(records[0]["device_graph"] == graph and records[0]["launch_backend"] == "prepared",
            "profile image or backend differs")
    fn = functions[shape]
    with torch.inference_mode():
        for loops in (5, 20):
            for _ in range(loops):
                fn(*tensors, result)
            torch.cuda.synchronize()
    save(path.parent / "verified.json", {"request": digest(req), "graph": graph["graph_sha256"],
                                         "pci": ref["pci"], "candidate": bundle.id})


def metrics(texts, graph, logical):
    call, = graph["calls"]
    name = call["symbol"]
    rows = _parse_pmc_blocks(texts["base"])
    base = next((x for x in rows if x["kernel_name"] == name), None)
    if base is None:
        return None
    parsed = parse_hipprof_triple_pmc(texts["base"], texts["read"], texts["write"],
                                       logical_read_bytes=logical[0], logical_write_bytes=logical[1])
    row = next(x for x in parsed["kernels"] if x["kernel_name"] == name)
    if (row["workgroup_size"] != math.prod(call["block"])
            or row["grid_blocks"] != math.prod(call["grid"])):
        return None
    observed = {key: row[key] for key in ("kernel_time_us", "l2_read_kb", "l2_write_kb",
                                          "l2_read_amplification", "l2_write_amplification")}
    for key, field in (("l2_hit_pct", "L2 cache hit rate"), ("l1_stall_pct", "L1 cache unit is stalled")):
        observed[key] = _parse_float(base.get(field))
    return {**observed, **parsed["dynamic_unknown"]}


def collect(engine, receipt, folder):
    """Hardware failure is disclosed as missing evidence, not zero utilization."""
    start = time.monotonic()
    report = read(receipt["report"])
    sid = min(receipt["wall"], key=lambda k: (receipt["wall"][k], k))
    graph = graph_map(report)[sid]
    dims = next(r["values"] for r in report["coverage"] if r["shape_id"] == sid)
    info = {"shape_id": sid, "pci": receipt["pci"], "candidate_id": receipt["candidate_id"],
            "report": receipt["report_sha256"], "graph": graph["graph_sha256"], "metrics": None,
            "status": "unavailable", "modes": []}
    outputs = {}
    for mode, flags in (("base", []), ("read", ["--pmc-read"]), ("write", ["--pmc-write"])):
        root = folder / mode
        req = root / "request.json"
        save(req, {"receipt": receipt, "shape_id": sid, "mode": mode})
        cmd = ["/opt/dtk/bin/hipprof", "--pmc", *flags, "-d", str(root / "temp"), "-o", str(root / "out"),
               sys.executable, "-B", "-m", "optimization.hip_forge_profile", str(req)]
        try:
            part = subprocess.run(cmd, env=engine.bound_env, cwd=ROOT, capture_output=True,
                                  timeout=120, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            info["status"] = type(exc).__name__
            break
        log = root / "profile.log"
        log.write_bytes(part.stdout + b"\n" + part.stderr)
        proof = root / "verified.json"
        info["modes"].append({"mode": mode, "rc": part.returncode, "log_sha256": sha(log)})
        if part.returncode or not proof.is_file():
            info["status"] = "missing_profile"
            break
        require(read(proof) == {"request": digest(read(req)), "graph": graph["graph_sha256"],
                                "pci": receipt["pci"], "candidate": receipt["candidate_id"]},
                "unmatched PMC trace")
        outputs[mode] = "\n".join(p.read_text(encoding="utf8", errors="replace")
                                  for p in sorted(root.rglob("*")) if p.suffix in (".log", ".txt", ".csv"))
    if len(outputs) == 3:
        info["metrics"] = metrics(outputs, graph, _logical_io_bytes(engine.task_key, dims))
        info["status"] = "matched" if info["metrics"] else "unmatched_symbol_or_geometry"
    info["seconds"] = time.monotonic() - start
    save(folder / "profile.json", info)
    return info


def attach(offer, profile, receipt):
    if not profile or not profile.get("metrics"):
        return
    graph = graph_map(read(receipt["report"]))[profile["shape_id"]]
    if graph["graph_sha256"] != profile["graph"] or receipt["pci"] != profile["pci"]:
        return
    for group in offer["groups"].values():
        if profile["shape_id"] in [d["shape"] for d in group["details"]]:
            group["same_graph_initial_pmc"] = {k: profile[k] for k in ("shape_id", "graph", "metrics",
                                                                       "candidate_id", "report")}


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
