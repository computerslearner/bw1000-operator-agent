"""Normalize optional BW1000 profile evidence without inventing counters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


UNKNOWN_DYNAMIC = ("occupancy", "dram_bytes", "dynamic_mmac", "vgpr_active", "sgpr_active")


def ingest_profile(path: str | Path) -> dict[str, Any]:
    """Read an evaluation/profile JSON and expose only observed fields.

    Missing profile counters remain ``unknown``.  Static MMAC opcodes are
    retained as static evidence and are never promoted to dynamic utilization.
    """
    source = Path(path).resolve()
    data = json.loads(source.read_text(encoding="utf-8"))
    profile = data.get("profile") if isinstance(data.get("profile"), Mapping) else {}
    kernel_static = data.get("kernel_static") if isinstance(data.get("kernel_static"), Mapping) else {}
    kernel_dynamic = data.get("kernel_dynamic") if isinstance(data.get("kernel_dynamic"), Mapping) else {}
    dynamic = {}
    for field in UNKNOWN_DYNAMIC:
        value = kernel_dynamic.get(field, profile.get(field))
        dynamic[field] = value if value is not None else "unknown"
    timing = data.get("timing") if isinstance(data.get("timing"), Mapping) else {}
    shape_rows = timing.get("shapes") if isinstance(timing.get("shapes"), list) else []
    return {
        "source": str(source),
        "status": profile.get("status", "unknown"),
        "profile_evidence": profile,
        "kernel_static": kernel_static,
        "static_mmac": kernel_static.get("mmac_instructions", "unknown"),
        "kernel_dynamic": dynamic,
        "shape_count": len(shape_rows),
        "timing_shapes": [
            {"shape_id": row.get("shape_id"), "event_speedup": row.get("event_speedup"),
             "wall_speedup": row.get("wall_speedup")}
            for row in shape_rows if isinstance(row, Mapping)
        ],
        "measurement_boundary": "profile fields are measured only when present in the source evidence",
    }
