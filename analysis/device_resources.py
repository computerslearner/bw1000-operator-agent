"""Describe resources visible in exported launch graphs and bind them to source evidence."""
import json
import math
from pathlib import Path

from optimization.candidates import CandidateStore
from optimization.device_worker import CACHE
from runner.observation import digest


def resources(case):
    graph = case["graph"]
    uses = []
    for index, (dims, dtype) in enumerate(graph["workspace"], start=len(case["io"])):
        calls = [j for j, launch in enumerate(graph["calls"]) if index in launch["args"]]
        size = math.prod(dims) * {"float16":2,"float32":4}[dtype]
        uses.append({"argument":index,"bytes":size,"first_launch":min(calls) if calls else None,
                     "last_launch":max(calls) if calls else None})
    calls = graph["calls"]
    live = [sum(w["bytes"] for w in uses if w["first_launch"] is not None and
                w["first_launch"] <= i <= w["last_launch"]) for i in range(len(calls))]
    return {"launch_count":len(calls),"workspace_allocated_bytes":sum(w["bytes"] for w in uses),
            "first_to_last_use_peak_bytes":max(live,default=0),"workspace":uses,
            "launches":[{k:c[k] for k in ("symbol","grid","block","shared","args")} for c in calls]}


def bound_package(report):
    cid = report["source_candidate_id"]
    candidate = CandidateStore().load(cid,task_key=report["task_key"],task_hash=report["task_hash"])
    if candidate.manifest_sha256 != report["source_manifest_sha256"]:
        raise ValueError("source manifest mismatch")
    expected = report["device_packages"][cid]
    pkg = next((p for p in CACHE.rglob(cid+".json") if digest(p)==expected),None)
    if pkg is None:
        raise ValueError("bound device package is unavailable")
    bundle = json.loads(pkg.read_bytes())
    if bundle["plan"] != report["plan"] or bundle["manifest"] != candidate.manifest_sha256:
        raise ValueError("unexpected package binding")
    return candidate,pkg,bundle


def describe(report):
    candidate,pkg,bundle=bound_package(report)
    return {"candidate":candidate.id,"manifest_sha256":candidate.manifest_sha256,
            "package_sha256":digest(pkg),"files":candidate.manifest["files"],"plan":report["plan"],
            "shapes":{k:resources(case) for k,case in bundle["cases"].items()},
            "limits":["hardware DRAM transactions","private register liveness","occupancy"]}

def source_feedback(report):
    """Describe cross-launch workspace lifetimes for the exact evaluated source."""
    if report.get("source_candidate_id") not in report.get("device_packages", {}):
        return {"available": False, "reason": "evaluation has no bound device package"}
    evidence = describe(report)
    shapes = {}
    for name, graph in evidence["shapes"].items():
        shapes[name] = {field: graph[field] for field in
                        ("launch_count", "workspace_allocated_bytes", "first_to_last_use_peak_bytes", "workspace")}
    return {"available": True, "source_candidate_id":evidence["candidate"],
            "source_manifest_sha256":evidence["manifest_sha256"], "device_package_sha256":evidence["package_sha256"],
            "shapes":shapes, "scope":"compiled launch graph and explicit workspaces",
            "unobserved":evidence["limits"]+["retention versus recomputation inside one kernel","physical HBM bytes"],
            "decision":"An intermediate passed between launches can motivate a fusion or recomputation hypothesis. "
                       "Compare measured normal-call times and check rounding after the change."}
