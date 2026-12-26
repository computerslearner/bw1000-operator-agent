"""Canonical, evidence-bound snapshots of the BW1000/HW1000 device.

The device probe already records a useful ``hardware.json`` file, but its
shape is tied to the probe implementation.  This module converts that record
to a small, stable representation that an optimization campaign can freeze
and pass to an agent.  Dynamic counters remain ``None`` when the profiler did
not provide a validated value.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = "hcu-hardware-v1"
_HEX64 = set("0123456789abcdef")


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return str(value)


def _integer(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _finite_number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tool_output(tools: Mapping[str, Any], name: str) -> str | None:
    item = tools.get(name)
    if isinstance(item, Mapping):
        return _text(item.get("stdout"))
    return _text(item)


def normalize_hardware_record(record: Mapping[str, Any], *, source_path: str | None = None,
                              source_sha256: str | None = None) -> dict[str, Any]:
    """Convert a probe ``hardware.json`` record to the canonical snapshot.

    The function accepts a canonical snapshot as well, making it safe for
    callers that read a frozen record and want to revalidate it.  Missing
    dynamic fields stay ``None`` and are marked ``unknown`` in ``field_status``.
    """
    if not isinstance(record, Mapping):
        raise ValueError("hardware record must be an object")
    if record.get("schema_version") == SCHEMA_VERSION:
        snapshot = copy.deepcopy(dict(record))
        if source_path is not None:
            snapshot.setdefault("provenance", {})["source_path"] = source_path
        if source_sha256 is not None:
            snapshot.setdefault("provenance", {})["source_sha256"] = source_sha256
        validate_snapshot(snapshot)
        return snapshot

    properties = record.get("hip_properties")
    if not isinstance(properties, Mapping):
        properties = {}
    device = record.get("device")
    if not isinstance(device, Mapping):
        device = {}
    tools = record.get("tools")
    if not isinstance(tools, Mapping):
        tools = {}

    pci = _text(properties.get("pci_bus_id") or device.get("pci_bus_id"))
    arch = _text(properties.get("arch") or device.get("arch"))
    product = _text(properties.get("name") or device.get("name"))
    if not pci or not arch:
        raise ValueError("hardware record lacks PCI or architecture identity")

    raw_static = record.get("kernel_static") if isinstance(record.get("kernel_static"), Mapping) else {}
    raw_dynamic = record.get("kernel_dynamic") if isinstance(record.get("kernel_dynamic"), Mapping) else {}
    memory_clock_khz = _integer(properties.get("memory_clock_khz"))
    memory_bus_width_bits = _integer(properties.get("memory_bus_width_bits"))
    device_clock_khz = _integer(properties.get("device_clock_khz"))
    theoretical_bandwidth = None
    if memory_clock_khz is not None and memory_bus_width_bits is not None:
        # BW1000 reports the memory clock and bus width in hipDeviceProp_t.
        # Keep the DDR transfer factor explicit.  This is a theoretical upper
        # bound and must never be presented as measured DRAM traffic.
        theoretical_bandwidth = memory_clock_khz * 1000 * (memory_bus_width_bits // 8) * 2
    static = {
        "threads_per_block": _integer(raw_static.get("threads_per_block")),
        "grid": raw_static.get("grid"),
        "dynamic_lds_bytes": _integer(raw_static.get("dynamic_lds_bytes")),
        "vgpr_per_thread": _integer(raw_static.get("vgpr_per_thread")),
        "sgpr_per_wave": _integer(raw_static.get("sgpr_per_wave")),
        "mmac_opcode": _text(raw_static.get("mmac_opcode")),
        "mmac_static_count": _integer(raw_static.get("mmac_static_count")),
        "device_package_sha256": _text(raw_static.get("device_package_sha256")),
    }
    dynamic = {
        "mmac_instructions": _finite_number(raw_dynamic.get("mmac_instructions")),
        "occupancy": _finite_number(raw_dynamic.get("occupancy", record.get("measured_occupancy"))),
        "dram_bytes": _finite_number(raw_dynamic.get("dram_bytes", record.get("measured_dram_bytes"))),
        "physical_register_liveness": _finite_number(raw_dynamic.get("physical_register_liveness", record.get("physical_register_liveness"))),
        "lds_transactions": _finite_number(raw_dynamic.get("lds_transactions")),
        "stall_reason": _text(raw_dynamic.get("stall_reason")),
    }
    dynamic_status = {
        key: ("measured" if value is not None else "unknown")
        for key, value in dynamic.items()
    }
    snapshot = {
        "schema_version": SCHEMA_VERSION,
        "identity": {
            "product": product,
            "arch": arch,
            "arch_family": arch.split(":", 1)[0],
            "wavefront_size": _integer(properties.get("wavefront_size")),
            "compute_units": _integer(properties.get("compute_units")),
            "pci_bus_id": pci.lower(),
        },
        "limits": {
            "max_threads_per_block": _integer(properties.get("max_threads_per_block")),
            "max_threads_per_compute_unit": _integer(properties.get("max_threads_per_compute_unit")),
            "max_block_dimensions": properties.get("max_block_dimensions"),
            "max_grid_dimensions": properties.get("max_grid_dimensions"),
            "lds_bytes_per_block": _integer(properties.get("shared_memory_per_block_bytes")),
            "lds_bytes_per_compute_unit": _integer(properties.get("shared_memory_per_compute_unit_bytes")),
            "registers_per_block": _integer(properties.get("registers_per_block")),
            "device_memory_bytes": _integer(properties.get("device_memory_bytes")),
        },
        "memory": {
            "device_clock_khz": device_clock_khz,
            "memory_clock_khz": memory_clock_khz,
            "memory_bus_width_bits": memory_bus_width_bits,
            "theoretical_bandwidth_bytes_per_second": theoretical_bandwidth,
            "bandwidth_source": "static_hipDeviceProp_upper_bound"
            if theoretical_bandwidth is not None else "unknown",
        },
        "software": {
            "hip": _text(record.get("hip")),
            "torch": _text(record.get("torch")),
            "python": _text(record.get("python")),
            "hipcc": _tool_output(tools, "hipcc"),
            "hipprof": _tool_output(tools, "hipprof"),
            "tilelang_git": _tool_output(tools, "tilelang_git"),
            "project_git": _tool_output(tools, "project_git"),
        },
        "kernel_static": {
            **static,
        },
        "kernel_dynamic": dynamic,
        "field_status": {
            "identity": "measured",
            "limits": "measured",
            "software": "measured",
            "kernel_static": {key: ("static" if value is not None else "unknown") for key, value in static.items()},
            "kernel_dynamic": dynamic_status,
        },
        "binding": {
            "candidate_id": None,
            "shape_id": None,
            "profile_sha256": None,
            "device_package_sha256": None,
        },
        "provenance": {
            "source_path": source_path,
            "source_sha256": source_sha256,
            "property_source": record.get("property_source", "DTK hipDeviceProp_t")
            if isinstance(record.get("property_source", "DTK hipDeviceProp_t"), str)
            else "DTK hipDeviceProp_t",
            "captured_unix": _finite_number(record.get("captured_unix")),
        },
    }
    validate_snapshot(snapshot)
    return snapshot


def validate_snapshot(snapshot: Mapping[str, Any], *, expected_pci: str | None = None,
                      expected_arch: str | None = None) -> None:
    """Validate the identity and type boundaries needed by a campaign."""
    if not isinstance(snapshot, Mapping) or snapshot.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported hardware snapshot schema")
    identity = snapshot.get("identity")
    limits = snapshot.get("limits")
    if not isinstance(identity, Mapping) or not isinstance(limits, Mapping):
        raise ValueError("hardware snapshot lacks identity or limits")
    pci = _text(identity.get("pci_bus_id"))
    arch = _text(identity.get("arch"))
    if not pci or not arch:
        raise ValueError("hardware snapshot lacks PCI or architecture identity")
    if expected_pci is not None and pci.lower() != str(expected_pci).lower():
        raise ValueError("hardware snapshot PCI identity differs")
    if expected_arch is not None:
        expected = str(expected_arch).lower()
        if arch.lower() != expected and identity.get("arch_family", "").lower() != expected:
            raise ValueError("hardware snapshot architecture differs")
    for key in ("wavefront_size", "compute_units"):
        value = identity.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
            raise ValueError(f"invalid hardware identity field: {key}")
    for key in ("max_threads_per_block", "lds_bytes_per_block", "registers_per_block"):
        value = limits.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise ValueError(f"invalid hardware limit field: {key}")
    dynamic = snapshot.get("kernel_dynamic", {})
    if not isinstance(dynamic, Mapping):
        raise ValueError("kernel_dynamic must be an object")
    for key, value in dynamic.items():
        if value is not None and _finite_number(value) is None and key != "stall_reason":
            raise ValueError(f"invalid dynamic field: {key}")


def load_snapshot(path: str | Path, *, expected_pci: str | None = None,
                  expected_arch: str | None = None) -> dict[str, Any]:
    """Load and normalize a hardware record, preserving its source digest."""
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"hardware snapshot does not exist: {path}")
    try:
        record = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid hardware snapshot: {path}") from exc
    if record.get("schema_version") == SCHEMA_VERSION:
        # A canonical snapshot is already self-described.  Do not rewrite its
        # provenance with the path from which it was loaded, otherwise reading
        # the same frozen snapshot would change its digest.
        snapshot = normalize_hardware_record(record)
    else:
        snapshot = normalize_hardware_record(record, source_path=str(path), source_sha256=_sha256(path))
    validate_snapshot(snapshot, expected_pci=expected_pci, expected_arch=expected_arch)
    return snapshot


def snapshot_digest(snapshot: Mapping[str, Any]) -> str:
    """Return a stable digest for the exact canonical snapshot object."""
    validate_snapshot(snapshot)
    data = json.dumps(snapshot, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def legacy_snapshot_digest(snapshot: Mapping[str, Any]) -> str:
    """Digest the pre-memory-extension v1 projection for old campaigns.

    Campaigns created before the static memory fields were exposed remain
    valid when the source bytes and all old fields are unchanged.  New
    campaigns bind the enriched digest from :func:`snapshot_digest`.
    """
    validate_snapshot(snapshot)
    legacy = copy.deepcopy(dict(snapshot))
    legacy.pop("memory", None)
    data = json.dumps(legacy, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def bind_snapshot(snapshot: Mapping[str, Any], *, candidate_id: str | None = None,
                  shape_id: str | None = None, profile_sha256: str | None = None,
                  device_package_sha256: str | None = None) -> dict[str, Any]:
    """Attach candidate/shape evidence to a validated snapshot."""
    validate_snapshot(snapshot)
    bound = copy.deepcopy(dict(snapshot))
    bound["binding"] = {
        "candidate_id": candidate_id,
        "shape_id": shape_id,
        "profile_sha256": profile_sha256,
        "device_package_sha256": device_package_sha256,
    }
    validate_snapshot(bound)
    return bound


def write_snapshot(snapshot: Mapping[str, Any], path: str | Path) -> str:
    """Write a canonical snapshot and return its canonical digest."""
    validate_snapshot(snapshot)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return snapshot_digest(snapshot)

