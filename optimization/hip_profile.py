"""Normalize HIP profile and ISA observations without inventing counters.

Only values present in the supplied evidence are marked as measured.  Dynamic
occupancy, bandwidth and stall fields stay ``"unknown"`` when the BW1000 tool
does not emit them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

UNKNOWN = "unknown"
SCHEMA_VERSION = "hcu-hip-profile-v1"
DYNAMIC_FIELDS = (
    "occupancy", "dram_bytes", "dram_bandwidth_bytes_per_second",
    "mmac_utilization", "lds_bank_conflicts", "stall_reason",
)
STATIC_FIELDS = (
    "kernel_count", "launch_sequence", "grid", "block", "threads",
    "lds_bytes", "vgpr_per_thread", "sgpr_per_wave", "spill_status",
    "static_mmac_instructions", "isa_summary", "device_package_sha256",
)
TIMING_FIELDS = ("kernel_median_us", "complete_call_median_us", "complete_call_p90_us")


def _value(mapping: Mapping[str, Any], *keys: str, default: Any = UNKNOWN) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _number(value: Any) -> int | float | str:
    if value == UNKNOWN:
        return UNKNOWN
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"profile numeric field must be a number or unknown, got {value!r}")
    return value


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_profile(record: Mapping[str, Any], *, candidate_id: str, shape_id: str,
                      source_path: str | None = None, source_sha256: str | None = None,
                      hardware_snapshot_sha256: str | None = None) -> dict[str, Any]:
    """Create a stable profile fact record from raw hipprof/evaluation output."""
    if not isinstance(record, Mapping):
        raise ValueError("profile record must be an object")
    timing = record.get("timing") if isinstance(record.get("timing"), Mapping) else record
    profile = record.get("profile") if isinstance(record.get("profile"), Mapping) else record
    static = record.get("kernel_static") if isinstance(record.get("kernel_static"), Mapping) else {}
    dynamic = record.get("kernel_dynamic") if isinstance(record.get("kernel_dynamic"), Mapping) else {}
    isa = record.get("isa") if isinstance(record.get("isa"), Mapping) else {}
    calls = record.get("calls") if isinstance(record.get("calls"), list) else []

    launch_sequence = _value(record, "launch_sequence")
    if launch_sequence == UNKNOWN and calls:
        launch_sequence = [dict(call) for call in calls if isinstance(call, Mapping)]
    grid = _value(record, "grid", "launch_grid", default=_value(static, "grid"))
    block = _value(record, "block", "launch_block", default=_value(static, "block"))
    threads = _value(record, "threads", "threads_per_block", default=_value(static, "threads_per_block"))
    if threads == UNKNOWN and isinstance(block, (list, tuple)) and len(block) == 3:
        # This is a direct property of the recorded launch tuple, not an
        # occupancy inference, so it is safe to derive.
        try:
            threads = int(block[0]) * int(block[1]) * int(block[2])
        except (TypeError, ValueError):
            threads = UNKNOWN

    facts: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "binding": {
            "candidate_id": candidate_id,
            "shape_id": shape_id,
            "source_path": source_path,
            "source_sha256": source_sha256,
            "hardware_snapshot_sha256": hardware_snapshot_sha256,
        },
        "static": {
            "kernel_count": _value(record, "kernel_count", default=len(calls) if calls else UNKNOWN),
            "launch_sequence": launch_sequence,
            "grid": grid,
            "block": block,
            "threads": threads,
            "lds_bytes": _value(record, "lds_bytes", "dynamic_lds_bytes", default=_value(static, "dynamic_lds_bytes")),
            "vgpr_per_thread": _value(record, "vgpr_per_thread", default=_value(static, "vgpr_per_thread")),
            "sgpr_per_wave": _value(record, "sgpr_per_wave", default=_value(static, "sgpr_per_wave")),
            "spill_status": _value(record, "spill_status", default=_value(static, "spill_status")),
            "static_mmac_instructions": _value(record, "static_mmac_instructions", "mmac_static_count",
                                                default=_value(static, "mmac_static_count", "mmac_instructions")),
            "isa_summary": _value(record, "isa_summary", default=isa),
            "device_package_sha256": _value(record, "device_package_sha256",
                                             default=_value(static, "device_package_sha256")),
        },
        "timing": {
            "kernel_median_us": _value(timing, "kernel_median_us", "kernel_median"),
            "complete_call_median_us": _value(timing, "complete_call_median_us", "complete_call_median_us",
                                               "wall_median_us", "complete_call_wall_us"),
            "complete_call_p90_us": _value(timing, "complete_call_p90_us", "complete_call_p90",
                                            "wall_p90_us"),
        },
        "dynamic": {},
        "field_status": {},
    }
    for field in DYNAMIC_FIELDS:
        value = _value(dynamic, field, default=_value(profile, field))
        facts["dynamic"][field] = value
    for section in ("static", "timing", "dynamic"):
        facts["field_status"][section] = {
            key: ("unknown" if value == UNKNOWN else "measured")
            for key, value in facts[section].items()
        }
    validate_profile(facts, candidate_id=candidate_id, shape_id=shape_id)
    return facts


def validate_profile(profile: Mapping[str, Any], *, candidate_id: str | None = None,
                     shape_id: str | None = None) -> None:
    if profile.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported HIP profile schema")
    binding = profile.get("binding")
    if not isinstance(binding, Mapping) or not isinstance(binding.get("candidate_id"), str):
        raise ValueError("HIP profile lacks candidate binding")
    if candidate_id is not None and binding["candidate_id"] != candidate_id:
        raise ValueError("HIP profile candidate binding mismatch")
    if shape_id is not None and binding.get("shape_id") != shape_id:
        raise ValueError("HIP profile shape binding mismatch")
    for section in ("static", "timing", "dynamic"):
        if not isinstance(profile.get(section), Mapping):
            raise ValueError(f"HIP profile lacks {section} facts")
    for field in DYNAMIC_FIELDS:
        _number(profile["dynamic"].get(field, UNKNOWN))
    for field in ("kernel_median_us", "complete_call_median_us", "complete_call_p90_us"):
        _number(profile["timing"].get(field, UNKNOWN))


def profile_digest(profile: Mapping[str, Any]) -> str:
    validate_profile(profile)
    encoded = json.dumps(profile, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_profile(path: str | Path, *, candidate_id: str | None = None,
                 shape_id: str | None = None) -> dict[str, Any]:
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"HIP profile does not exist: {path}")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid HIP profile: {path}") from exc
    if candidate_id is None:
        binding = record.get("binding") if isinstance(record, Mapping) else None
        candidate_id = binding.get("candidate_id") if isinstance(binding, Mapping) else None
    if shape_id is None:
        binding = record.get("binding") if isinstance(record, Mapping) else None
        shape_id = binding.get("shape_id") if isinstance(binding, Mapping) else None
    if not isinstance(candidate_id, str) or not isinstance(shape_id, str):
        raise ValueError("profile loading requires candidate_id and shape_id")
    # Reuse an already normalized HCU profile without normalizing it a second
    # time.  This preserves measured static sections such as MMAC, LDS and
    # launch geometry when a context is resumed from a prior receipt.
    if isinstance(record, Mapping) and record.get("schema_version") == SCHEMA_VERSION:
        validate_profile(record, candidate_id=candidate_id, shape_id=shape_id)
        return dict(record)
    return normalize_profile(record, candidate_id=candidate_id, shape_id=shape_id,
                             source_path=str(path), source_sha256=_digest(path),
                             hardware_snapshot_sha256=(record.get("binding", {}).get("hardware_snapshot_sha256")
                                                       if isinstance(record.get("binding"), Mapping) else None))

