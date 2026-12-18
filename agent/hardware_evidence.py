"""Small run-bound BW1000 hardware snapshot for candidate admission."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "bw1000-hardware-evidence-v1"
REQUIRED = {"run_id", "platform", "device", "workload", "launch", "resources", "provenance"}


def _sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


def build_snapshot(*, run_id: str, pci: str, image_digest: str, model: str, arch: str,
                   shape: str, dims: list[int], dtype: str, layout: str,
                   grid: list[int], block: list[int], tile: list[int],
                   elements_per_thread: int, dynamic_lds_bytes: int,
                   registers: dict[str, Any], occupancy: dict[str, Any],
                   provenance: dict[str, Any]) -> dict[str, Any]:
    snapshot = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id,
        "platform": {"family": "BW1000", "facts_namespace": "bw1000", "arch": arch},
        "device": {"pci": pci, "image_digest": image_digest, "model": model, "arch": arch},
        "workload": {"shape": shape, "dims": list(dims), "dtype": dtype, "layout": layout},
        "launch": {"grid": list(grid), "block": list(block), "tile": list(tile),
                    "elements_per_thread": elements_per_thread,
                    "dynamic_lds_bytes": dynamic_lds_bytes},
        "resources": {"registers": copy.deepcopy(registers), "occupancy": copy.deepcopy(occupancy)},
        "provenance": copy.deepcopy(provenance),
    }
    validate_snapshot(snapshot)
    return snapshot


def validate_snapshot(snapshot: dict[str, Any], *, expected_run_id: str | None = None,
                      expected_pci: str | None = None) -> None:
    if not isinstance(snapshot, dict) or snapshot.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported hardware evidence schema")
    if set(snapshot) != {"schema_version", "run_id", "platform", "device", "workload", "launch", "resources", "provenance"}:
        raise ValueError("hardware evidence fields incomplete")
    if not snapshot["run_id"] or (expected_run_id and snapshot["run_id"] != expected_run_id):
        raise ValueError("hardware evidence run_id mismatch")
    platform = snapshot["platform"]
    if platform.get("family") != "BW1000" or platform.get("facts_namespace") != "bw1000":
        raise ValueError("CUDA/5090 facts cannot enter BW1000 snapshot")
    device = snapshot["device"]
    if expected_pci and device.get("pci") != expected_pci:
        raise ValueError("hardware evidence PCI mismatch")
    _sha(device.get("image_digest", "").removeprefix("sha256:"), "image_digest")
    if not device.get("model") or not device.get("arch"):
        raise ValueError("device model/architecture missing")
    workload = snapshot["workload"]
    if not workload.get("shape") or not isinstance(workload.get("dims"), list) or not workload.get("dtype") or not workload.get("layout"):
        raise ValueError("workload shape/dtype/layout incomplete")
    launch = snapshot["launch"]
    for key in ("grid", "block", "tile"):
        if not isinstance(launch.get(key), list) or not launch[key]:
            raise ValueError(f"launch {key} missing")
    if not isinstance(launch.get("elements_per_thread"), int) or launch["elements_per_thread"] <= 0:
        raise ValueError("elements_per_thread invalid")
    if not isinstance(launch.get("dynamic_lds_bytes"), int) or launch["dynamic_lds_bytes"] < 0:
        raise ValueError("dynamic LDS invalid")
    for name in ("registers", "occupancy"):
        value = snapshot["resources"].get(name)
        if not isinstance(value, dict) or value.get("source") not in {"measured", "prediction", "unavailable"}:
            raise ValueError(f"{name} source missing")
        if value.get("source") == "prediction" and value.get("status") == "measured":
            raise ValueError(f"{name} prediction marked measured")
    provenance = snapshot["provenance"]
    if not isinstance(provenance.get("evidence_paths"), list) or not isinstance(provenance.get("evidence_sha256"), dict):
        raise ValueError("hardware evidence provenance incomplete")


def snapshot_digest(snapshot: dict[str, Any]) -> str:
    validate_snapshot(snapshot)
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def bind_lineage(snapshot: dict[str, Any], lineage: dict[str, Any]) -> dict[str, Any]:
    validate_snapshot(snapshot)
    if lineage.get("run_id") != snapshot["run_id"]:
        raise ValueError("lineage and hardware snapshot run_id differ")
    bound = copy.deepcopy(snapshot)
    bound["lineage"] = {"candidate_id": lineage.get("candidate_id"),
                         "source_hash": lineage.get("source_hash"),
                         "proposal_hash": lineage.get("proposal_hash")}
    if not all(bound["lineage"].values()):
        raise ValueError("lineage binding incomplete")
    return bound


def write_manifest(paths: list[str | Path], output: str | Path) -> dict[str, str]:
    manifest = {str(Path(p)): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


__all__ = ["SCHEMA_VERSION", "build_snapshot", "validate_snapshot", "snapshot_digest",
           "bind_lineage", "write_manifest"]
