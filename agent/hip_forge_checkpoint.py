"""Bind post-freeze measurements to a read-only, independently pinned experiment list."""
from pathlib import Path

from agent.hip_forge_runtime import read, require, sha


def checkpoint(root: Path, out: Path, ctx: dict, experiment: str, pin: str | None):
    seal = root.parent / "checkpoint-d/manifest.json"
    if not pin and not seal.exists():
        return None
    require(seal.is_file() and not seal.is_symlink() and not seal.stat().st_mode & 0o222,
            "checkpoint D is not read-only")
    data = read(seal)
    site = data["deployments"].get(root.name)
    if not site and not pin:
        return None
    require(pin and sha(seal) == pin and data["q08_passed"] is True and site
            and data["commit"] == ctx["commit"] == read(root/"deployment.json")["commit"]
            and sha(root/"deployment.json") == site["sha256"], "checkpoint D mismatch")
    member = out.resolve().relative_to(root.resolve()).as_posix()
    fields = ("commit", "task_key", "pci", "index", "arm", "model_profile", "thinking", "origin_thinking")
    expected = {k: ctx.get(k) for k in fields}
    require(site["members"].get(member) == dict(expected, experiment=experiment),
            "unregistered checkpoint D member")
    return pin


def eligible(experiment, result, within_budget, pin):
    # Publication eligibility is independent of the speedup, arm, and C0/B origin.
    if not pin or not within_budget:
        return False
    if experiment == "search":
        return result["release"] is True
    if experiment == "reference":
        return result["origin"] == "v7_v2_frozen_packages" and result["new_model_requests"] == 0
    if experiment == "expand":
        return result["model_requests"] == 0 and 0 < result["correct"] == len(result["rows"])
    return False


def verify_record(folder, record, experiment):
    pin = checkpoint(folder.parents[2], folder, record["context"], experiment, record.get("checkpoint_d"))
    require(record["formal_performance_eligible"] is eligible(
        experiment, record["initial"], record.get("within_budget", True), pin),
        "invalid formal eligibility")
    return pin
