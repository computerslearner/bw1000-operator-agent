"""Compact triple-PMC (`--pmc`, `--pmc-read`, `--pmc-write`) parser & collector for BW1000.

Filters out non-target PyTorch setup kernels (Philox/distribution/elementwise)
and noisy host/queue metadata (PID, TID, queue ID, signal handle), returning
ONLY the 9 core dynamic performance metrics plus L2 read/write amplification
ratios for high-signal LLM reasoning.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any

NOISE_KERNEL_SUBSTRINGS = (
    "distribution_elementwise",
    "Philox",
    "vectorized_elementwise",
    "unrolled_elementwise",
    "fill_kernel",
)


def _parse_float(val: str | None) -> float | None:
    if val is None:
        return None
    m = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", str(val))
    return float(m.group(0)) if m else None


def _parse_int(val: str | None) -> int | None:
    f = _parse_float(val)
    return int(round(f)) if f is not None else None


def parse_pmc_text(text: str) -> list[dict[str, str]]:
    """Parse raw hipprof PMC text blocks, skipping PyTorch setup/noise kernels."""
    blocks = (text or "").split("kernel-name:")
    parsed: list[dict[str, str]] = []
    seen_names: dict[str, dict[str, str]] = {}
    for blk in blocks[1:]:
        lines = blk.splitlines()
        if not lines:
            continue
        kname = lines[0].strip().strip('"')
        if any(bad in kname for bad in NOISE_KERNEL_SUBSTRINGS):
            continue
        fields: dict[str, str] = {"kernel_name": kname}
        for line in lines[1:]:
            m = re.match(r"^\s*([A-Za-z0-9 _-]+?)\s{2,}(.+?)\s*$", line)
            if m:
                fields[m.group(1).strip()] = m.group(2).strip()
        # Keep the last dispatch of each target kernel (warmed up, post-init)
        seen_names[kname] = fields
    for kname, fields in seen_names.items():
        parsed.append(fields)
    return parsed


def build_compact_pmc_view(
    *,
    base_pmc_text: str,
    read_pmc_text: str = "",
    write_pmc_text: str = "",
    logical_input_bytes: int | None = None,
    logical_output_bytes: int | None = None,
) -> dict[str, Any]:
    """Merge --pmc, --pmc-read, --pmc-write into a compact 9-metric model view."""
    base_list = parse_pmc_text(base_pmc_text)
    read_map = {k["kernel_name"]: k for k in parse_pmc_text(read_pmc_text)}
    write_map = {k["kernel_name"]: k for k in parse_pmc_text(write_pmc_text)}

    kernels_out: list[dict[str, Any]] = []
    for rec in base_list:
        kname = rec["kernel_name"]
        r_rec = read_map.get(kname, {})
        w_rec = write_map.get(kname, {})

        ktime_s = _parse_float(rec.get("kernel time"))
        ktime_us = round(ktime_s * 1e6, 3) if ktime_s is not None else None
        grid_threads = _parse_int(rec.get("grid size"))
        wg_size = _parse_int(rec.get("work group size"))
        grid_blocks = (grid_threads // wg_size) if (grid_threads and wg_size) else None

        l2_read_kb = _parse_float(r_rec.get("size of L2 cache read"))
        l2_read_req = _parse_float(r_rec.get("number of L2 cache read requests"))
        l2_write_kb = _parse_float(w_rec.get("size of L2 cache write"))
        l2_write_req = _parse_float(w_rec.get("number of L2 cache write requests"))

        l2_read_amp = (
            round((l2_read_kb * 1024.0) / logical_input_bytes, 3)
            if (l2_read_kb is not None and logical_input_bytes and logical_input_bytes > 0)
            else None
        )
        l2_write_amp = (
            round((l2_write_kb * 1024.0) / logical_output_bytes, 3)
            if (l2_write_kb is not None and logical_output_bytes and logical_output_bytes > 0)
            else None
        )

        kernels_out.append({
            "kernel_name": kname[:80],
            "grid_blocks": grid_blocks,
            "workgroup_size": wg_size,
            "kernel_us": ktime_us,
            "vgpr": _parse_int(rec.get("vgpr count")),
            "sgpr": _parse_int(rec.get("sgpr count")),
            "agpr": 0,  # gfx936 verified: no independent AGPR file
            "lds_bytes": _parse_int(rec.get("shared memory size")),
            "scratch_bytes": _parse_int(rec.get("scratch size")),
            "alu_pct": round(_parse_float(rec.get("processed ALU instructions")) or 0.0, 3),
            "gflops": round(_parse_float(rec.get("performance")) or 0.0, 2),
            "lds_bank_conflict_pct": round(_parse_float(rec.get("shared memory bank conflict")) or 0.0, 3),
            "l1_active_pct": round(_parse_float(rec.get("L1 cache unit is active")) or 0.0, 3),
            "l1_stall_pct": round(_parse_float(rec.get("L1 cache unit is stalled")) or 0.0, 3),
            "l2_hit_pct": round(_parse_float(rec.get("L2 cache hit rate")) or 0.0, 3),
            "l2_read_kb": round(l2_read_kb, 2) if l2_read_kb is not None else None,
            "l2_read_requests": int(round(l2_read_req)) if l2_read_req is not None else None,
            "l2_read_amplification": l2_read_amp,
            "l2_write_kb": round(l2_write_kb, 2) if l2_write_kb is not None else None,
            "l2_write_requests": int(round(l2_write_req)) if l2_write_req is not None else None,
            "l2_write_amplification": l2_write_amp,
        })

    return {
        "kernels": kernels_out,
        "dynamic_unknown": {
            "measured_occupancy": None,
            "measured_dram_bytes": None,
            "per_reason_stall_breakdown": None,
        },
    }


def collect_triple_pmc(
    *,
    worker_cmd: list[str],
    out_dir: Path,
    logical_input_bytes: int | None = None,
    logical_output_bytes: int | None = None,
    hipprof_bin: str = "/opt/dtk/bin/hipprof",
    timeout_sec: int = 180,
) -> dict[str, Any]:
    """Run --pmc, --pmc-read, and --pmc-write on `worker_cmd` and return compact view."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["TMPDIR"] = str(out_dir)
    env["TMP"] = str(out_dir)
    env["TEMP"] = str(out_dir)

    texts: dict[str, str] = {}
    for flag, sub in (("--pmc", "pmc"), ("--pmc-read", "pmc_read"), ("--pmc-write", "pmc_write")):
        sub_dir = out_dir / sub
        sub_dir.mkdir(parents=True, exist_ok=True)
        cmd = [hipprof_bin, flag, "-d", str(sub_dir), "-o", str(sub_dir / "trace"), *worker_cmd]
        subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False, env=env)
        txt_files = sorted(sub_dir.rglob("*.txt"))
        texts[sub] = txt_files[0].read_text(encoding="utf-8", errors="ignore") if txt_files else ""

    view = build_compact_pmc_view(
        base_pmc_text=texts.get("pmc", ""),
        read_pmc_text=texts.get("pmc_read", ""),
        write_pmc_text=texts.get("pmc_write", ""),
        logical_input_bytes=logical_input_bytes,
        logical_output_bytes=logical_output_bytes,
    )
    view["raw_dir"] = str(out_dir)
    return view
