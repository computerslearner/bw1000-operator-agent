"""Collect and normalize Week 5 Monday parent baselines on BW1000.

Covers:
1. ReduceSum FP32 parent (op02_f32_weekly_v2, block=256, threads=128) on R05/R06/R07.
2. MMAC64 and MMAC128 FP16->FP32->FP16 parents on 1024^3 and 2048^3.

Strict separation:
- Normal full-call wall timing (with normal output allocation) runs in an
  uninstrumented process.
- hipprof kernel timing and PMC probing run in separate subprocesses.
- Missing or uncalibrated dynamic counters stay null/unknown.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


def _save_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def nearest_rank_p90(values: list[float]) -> float:
    if not values:
        raise ValueError("values must be non-empty")
    ordered = sorted(values)
    idx = max(0, math.ceil(0.9 * len(ordered)) - 1)
    return float(ordered[idx])


def summarize_samples(values: list[float], *, allocation_included: bool = True) -> dict[str, Any]:
    return {
        "samples_us": [float(v) for v in values],
        "median_us": float(statistics.median(values)),
        "p90_us": nearest_rank_p90(values),
        "allocation_included": allocation_included,
    }


def parse_elf_metadata(text: str) -> dict[str, Any]:
    """Parse AMDGPU/HCU YAML metadata and static v_mmac count from objdump text."""
    def _first_int(patterns: list[str]) -> int | None:
        for pat in patterns:
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                return int(m.group(1), 0)
        return None

    vgpr = _first_int([r"\.vgpr_count:\s*(\d+)", r"vgpr_count\s*[:=]\s*(\d+)"])
    sgpr = _first_int([r"\.sgpr_count:\s*(\d+)", r"sgpr_count\s*[:=]\s*(\d+)"])
    lds = _first_int([
        r"\.group_segment_fixed_size:\s*(\d+)",
        r"group_segment_fixed_size\s*[:=]\s*(\d+)",
    ])
    spill = _first_int([
        r"\.private_segment_fixed_size:\s*(\d+)",
        r"private_segment_fixed_size\s*[:=]\s*(\d+)",
    ])
    mmac_count = len(re.findall(r"\bv_mmac_[A-Za-z0-9_]+", text))
    return {
        "vgpr": vgpr,
        "sgpr": sgpr,
        "lds_bytes": lds,
        "spill_bytes": spill,
        "v_mmac_static_count": mmac_count,
    }


def compute_effective_bandwidth_gbps(min_bytes: int, kernel_us: float | None) -> float | None:
    """Minimum necessary bytes divided by kernel time (effective bandwidth only)."""
    if kernel_us is None or kernel_us <= 0 or min_bytes <= 0:
        return None
    return float(min_bytes / (kernel_us * 1e-6) / 1e9)


def normalize_pmc_counters(pmc_result: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep uncalibrated/missing PMC counters strictly null and unknown."""
    if not isinstance(pmc_result, Mapping):
        return {
            "measured_dram_bytes": None,
            "measured_occupancy": None,
            "wait_stall_cycles": None,
            "field_status": {
                "measured_dram_bytes": "unknown",
                "measured_occupancy": "unknown",
                "wait_stall_cycles": "unknown",
            },
            "raw_log_path": None,
            "probe_returncode": None,
            "probe_note": "PMC probe not run or unavailable",
        }
    ok = pmc_result.get("returncode") == 0
    dram = pmc_result.get("measured_dram_bytes") if ok else None
    occ = pmc_result.get("measured_occupancy") if ok else None
    wait = pmc_result.get("wait_stall_cycles") if ok else None
    return {
        "measured_dram_bytes": dram,
        "measured_occupancy": occ,
        "wait_stall_cycles": wait,
        "field_status": {
            "measured_dram_bytes": "measured" if dram is not None else "unknown",
            "measured_occupancy": "measured" if occ is not None else "unknown",
            "wait_stall_cycles": "measured" if wait is not None else "unknown",
        },
        "raw_log_path": pmc_result.get("raw_log_path"),
        "probe_returncode": pmc_result.get("returncode"),
        "probe_note": pmc_result.get("stderr") or pmc_result.get("note") or ("ok" if ok else "pmc_failed"),
    }


def build_parent_baseline_record(
    *,
    task_key: str,
    parent_label: str,
    dtype: str,
    numeric_profile: str,
    reference_expr: str,
    source_sha256: str,
    pci_bus_id: str,
    shape_id: str,
    dims: list[int],
    normal_wall: Mapping[str, Any],
    pytorch_wall: Mapping[str, Any],
    hipprof_info: Mapping[str, Any],
    elf_meta: Mapping[str, Any],
    pmc_info: Mapping[str, Any],
    min_bytes: int,
    correctness: Mapping[str, Any] | None = None,
    aa_control: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    parent_med = float(normal_wall["median_us"])
    torch_med = float(pytorch_wall["median_us"])
    ratio = torch_med / parent_med if parent_med > 0 else None
    kernel_us = hipprof_info.get("kernel_us")
    eff_bw = compute_effective_bandwidth_gbps(min_bytes, float(kernel_us) if kernel_us is not None else None)
    return {
        "task_key": task_key,
        "parent_label": parent_label,
        "pci_bus_id": pci_bus_id,
        "shape_id": shape_id,
        "dims": list(dims),
        "contract": {
            "dtype": dtype,
            "numeric_profile": numeric_profile,
            "reference_expr": reference_expr,
            "source_sha256": source_sha256,
        },
        "correctness": dict(correctness) if correctness is not None else {"status": "not_recorded"},
        "aa_control": dict(aa_control) if aa_control is not None else None,
        "timing": {
            "parent_wall": dict(normal_wall),
            "pytorch_wall": dict(pytorch_wall),
            "pytorch_over_parent_ratio": ratio,
            "boundary_note": "Uninstrumented full-call wall with normal output allocation; hipprof kernel time is recorded separately.",
        },
        "hipprof": {
            "kernel_us": kernel_us,
            "launch_count": hipprof_info.get("launch_count"),
            "grid": hipprof_info.get("grid"),
            "block": hipprof_info.get("block"),
            "kernel_name": hipprof_info.get("kernel_name"),
            "raw_trace_path": hipprof_info.get("raw_trace_path"),
        },
        "static_resources": {
            "vgpr": elf_meta.get("vgpr"),
            "sgpr": elf_meta.get("sgpr"),
            "lds_bytes": elf_meta.get("lds_bytes"),
            "spill_bytes": elf_meta.get("spill_bytes"),
            "v_mmac_static_count": elf_meta.get("v_mmac_static_count"),
            "note": "Static register count does not prove active wave occupancy.",
        },
        "derived": {
            "min_necessary_bytes": int(min_bytes),
            "effective_bandwidth_gbps": eff_bw,
            "effective_bandwidth_note": "min_necessary_bytes / hipprof_kernel_us; effective bandwidth only, not measured DRAM traffic.",
        },
        "dynamic_counters": dict(pmc_info),
    }


def _time_pair(fn_a, fn_b, *, warmup: int = 20, groups: int = 5, iters: int = 50) -> tuple[list[float], list[float]]:
    import torch

    for _ in range(warmup):
        fn_a()
        fn_b()
    torch.cuda.synchronize()
    a_us: list[float] = []
    b_us: list[float] = []
    for g in range(groups):
        order = [("a", fn_a, a_us), ("b", fn_b, b_us)] if g % 2 == 0 else [("b", fn_b, b_us), ("a", fn_a, a_us)]
        for _, fn, bucket in order:
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            t1 = time.perf_counter_ns()
            bucket.append((t1 - t0) / 1000.0 / iters)
    return a_us, b_us


def _inspect_compiled_elf(compiled_obj: Any, out_dir: Path, tag: str) -> dict[str, Any]:
    """Dump ELF metadata/ISA from compiled TileLang module when available."""
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = None
    for attr in ("lib_path", "so_path", "kernel_path"):
        val = getattr(compiled_obj, attr, None)
        if val and Path(str(val)).is_file():
            so_path = Path(str(val))
            break
    if so_path is None:
        adapter = getattr(compiled_obj, "adapter", None)
        if adapter is not None:
            for attr in ("lib_path", "so_path"):
                val = getattr(adapter, attr, None)
                if val and Path(str(val)).is_file():
                    so_path = Path(str(val))
                    break
    src_text = ""
    if hasattr(compiled_obj, "get_kernel_source"):
        try:
            src_text = str(compiled_obj.get_kernel_source() or "")
            (out_dir / f"{tag}.hip").write_text(src_text, encoding="utf-8")
        except Exception:
            pass
    if so_path is None:
        # Fallback: compile saved .hip to .hsaco with hipcc to inspect ELF metadata
        hip_file = out_dir / f"{tag}.hip"
        if hip_file.is_file():
            hsaco = out_dir / f"{tag}.hsaco"
            cmd = ["/opt/dtk/hip/bin/hipcc", "--genco", "--offload-arch=gfx936", str(hip_file), "-o", str(hsaco)]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
            if res.returncode == 0 and hsaco.is_file():
                so_path = hsaco
    if so_path is None:
        return {"vgpr": None, "sgpr": None, "lds_bytes": None, "spill_bytes": None, "v_mmac_static_count": None}

    objdump = "/opt/dtk/llvm/bin/llvm-objdump"
    if not Path(objdump).is_file():
        objdump = "llvm-objdump"
    combined = []
    for flags in (["--disassemble", "--mcpu=gfx936"], ["--notes"]):
        r = subprocess.run([objdump, *flags, str(so_path)], capture_output=True, text=True, timeout=60, check=False)
        if r.stdout:
            combined.append(r.stdout)
    # Also run readelf -n to reliably get AMDGPU note YAML metadata
    r_note = subprocess.run(["/opt/dtk/llvm/bin/llvm-readelf", "-n", str(so_path)], capture_output=True, text=True, timeout=30, check=False)
    if r_note.stdout:
        combined.append(r_note.stdout)
    dump_text = "\n".join(combined)
    (out_dir / f"{tag}.objdump.txt").write_text(dump_text, encoding="utf-8")
    return parse_elf_metadata(dump_text)


def _profile_subprocess(script_path: Path, case_name: str, out_dir: Path, *, with_pmc: bool = False) -> dict[str, Any]:
    prof_dir = out_dir / f"hipprof_{case_name}{'_pmc' if with_pmc else ''}"
    prof_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "/opt/dtk/bin/hipprof",
        *(["--pmc"] if with_pmc else ["--hip-trace", "--stats"]),
        "-d", str(prof_dir),
        "-o", str(prof_dir / "trace"),
        sys.executable, str(script_path), "--profile-case", case_name,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    log_path = prof_dir / "hipprof.log"
    log_path.write_text(
        f"CMD: {' '.join(cmd)}\nRC: {res.returncode}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}\n",
        encoding="utf-8",
    )
    if with_pmc:
        return normalize_pmc_counters({
            "returncode": res.returncode,
            "stderr": (res.stderr or res.stdout or "").strip()[:400],
            "raw_log_path": str(log_path),
            # Never auto-trust uncalibrated PMC counters as measured DRAM bytes
            "measured_dram_bytes": None,
            "measured_occupancy": None,
            "wait_stall_cycles": None,
        })

    # Parse hipprof stats / kernel trace csv for median kernel duration & launch count
    kernel_us = None
    launch_count = None
    kernel_name = None
    grid = None
    block = None
    for csv_path in sorted(prof_dir.rglob("*.csv")):
        try:
            with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
                rows = list(csv.DictReader(f))
        except Exception:
            continue
        if not rows:
            continue
        cols = set(rows[0].keys())
        # hipprof hip_kernel_trace.csv style
        if any("BeginNs" in c or "StartNs" in c for c in cols) and any("EndNs" in c for c in cols):
            start_key = next(c for c in rows[0] if "BeginNs" in c or "StartNs" in c)
            end_key = next(c for c in rows[0] if "EndNs" in c)
            name_key = next((c for c in rows[0] if "KernelName" in c or "Name" in c), None)
            durs = []
            for row in rows:
                kname = row.get(name_key, "") if name_key else ""
                if "main" in kname or "gemm" in kname or "reduce" in kname or not kernel_name:
                    try:
                        d_ns = float(row[end_key]) - float(row[start_key])
                        if d_ns > 0:
                            durs.append(d_ns / 1000.0)
                            if not kernel_name and kname:
                                kernel_name = kname
                    except Exception:
                        pass
            if durs:
                kernel_us = float(statistics.median(durs))
                launch_count = len(durs)
                break
        # hipprof stats csv style
        if "Name" in cols and ("AverageNs" in cols or "AvgNs" in cols):
            avg_key = "AverageNs" if "AverageNs" in cols else "AvgNs"
            calls_key = "Calls" if "Calls" in cols else None
            for row in rows:
                kname = row.get("Name", "")
                if "main" in kname or "gemm" in kname:
                    try:
                        kernel_us = float(row[avg_key]) / 1000.0
                        launch_count = int(float(row[calls_key])) if calls_key and row.get(calls_key) else None
                        kernel_name = kname
                        break
                    except Exception:
                        pass
    return {
        "kernel_us": kernel_us,
        "launch_count": launch_count,
        "grid": grid,
        "block": block,
        "kernel_name": kernel_name,
        "raw_trace_path": str(prof_dir),
    }


def _build_mmac(m: int, k: int, n: int, tile_m: int, tile_n: int, tile_k: int, threads: int, swizzle: bool):
    import torch
    import tilelang
    import tilelang.language as T

    macro = """
#if defined(__gfx936__) && !__has_builtin(__builtin_hcu_mmac_f32_16x16x16_f16) && __has_builtin(__builtin_amdgcn_mmac_f32_16x16x16f16)
#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16
#endif
"""
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]

    @T.prim_func
    def gemm(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
        with T.Kernel(n // tile_n, m // tile_m, threads=threads) as (bn, bm):
            T.import_source(macro)
            left = T.alloc_shared((tile_m, tile_k), "float16")
            right = T.alloc_shared((tile_k, tile_n), "float16")
            acc = T.alloc_fragment((tile_m, tile_n), "float32")
            if swizzle:
                T.annotate_layout({
                    left: tilelang.layout.make_swizzled_layout(left),
                    right: tilelang.layout.make_swizzled_layout(right),
                })
            T.clear(acc)
            for bk in T.serial(k // tile_k):
                T.copy(A[bm * tile_m, bk * tile_k], left)
                T.copy(B[bk * tile_k, bn * tile_n], right)
                T.gemm(left, right, acc)
            for i, j in T.Parallel(tile_m, tile_n):
                C[bm * tile_m + i, bn * tile_n + j] = T.Cast("float16", acc[i, j])

    return tilelang.compile(gemm, target={"kind": "hcu", "mcpu": arch})


def _run_profile_case(case_name: str, repo_root: Path) -> int:
    import torch

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from kernels.hcu.reduce_sum_fp32 import build as build_reduce

    torch.manual_seed(2026)
    if case_name.startswith("reduce_"):
        dims_map = {"reduce_R05": (1, 4097), "reduce_R06": (128, 4097), "reduce_R07": (4, 16384)}
        m, n = dims_map[case_name]
        x = torch.randn((m, n), device="cuda", dtype=torch.float32)
        fn = build_reduce(m, n, block=256, threads=128)
        y = torch.empty((m, 1), device="cuda", dtype=torch.float32)
        for _ in range(5):
            fn(x, y)
        torch.cuda.synchronize()
        for _ in range(20):
            fn(x, y)
        torch.cuda.synchronize()
        return 0
    if case_name.startswith("mmac"):
        parts = case_name.split("_")
        variant, size = parts[0], int(parts[1])
        if variant == "mmac64":
            fn = _build_mmac(size, size, size, 64, 64, 32, 128, False)
        else:
            fn = _build_mmac(size, size, size, 128, 128, 32, 256, True)
        a = torch.randn((size, size), device="cuda", dtype=torch.float16)
        b = torch.randn((size, size), device="cuda", dtype=torch.float16)
        c = torch.empty((size, size), device="cuda", dtype=torch.float16)
        for _ in range(5):
            fn(a, b, c)
        torch.cuda.synchronize()
        for _ in range(20):
            fn(a, b, c)
        torch.cuda.synchronize()
        return 0
    raise ValueError(f"unknown profile case: {case_name}")


def run_on_bw1000(out_dir: Path, repo_root: Path) -> dict[str, Any]:
    import torch

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from runner.device import verify_assigned_device
    from kernels.hcu.reduce_sum_fp32 import build as build_reduce

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dev = verify_assigned_device()
    pci = dev["pci_bus_id"]
    script_path = Path(__file__).resolve()
    reduce_src_sha = _sha256_file(repo_root / "kernels/hcu/reduce_sum_fp32.py")
    mmac_src_sha = _sha256_file(script_path)

    records: list[dict[str, Any]] = []
    torch.manual_seed(2026)

    # 1) ReduceSum FP32 parent (R05, R06, R07)
    for shape_id, (m, n) in (("R05", (1, 4097)), ("R06", (128, 4097)), ("R07", (4, 16384))):
        x = torch.randn((m, n), device="cuda", dtype=torch.float32)
        fn = build_reduce(m, n, block=256, threads=128)
        y_check = torch.empty((m, 1), device="cuda", dtype=torch.float32)
        fn(x, y_check)
        ref_check = torch.sum(x, dim=-1, keepdim=True)
        max_abs = float((y_check - ref_check).abs().max().item())

        def run_parent():
            y = torch.empty((m, 1), device="cuda", dtype=torch.float32)
            fn(x, y)
            return y

        def run_ref():
            return torch.sum(x, dim=-1, keepdim=True)

        aa1, aa2 = _time_pair(run_parent, run_parent)
        aa_s = statistics.median(aa1) / statistics.median(aa2)
        aa_d = max(aa_s, 1.0 / aa_s) - 1.0
        p_us, r_us = _time_pair(run_parent, run_ref)

        elf_meta = _inspect_compiled_elf(fn, out / "elf", f"reduce_{shape_id}")
        prof = _profile_subprocess(script_path, f"reduce_{shape_id}", out, with_pmc=False)
        prof["grid"] = [m, 1, 1]
        prof["block"] = [128, 1, 1]
        pmc = _profile_subprocess(script_path, f"reduce_{shape_id}", out, with_pmc=True) if shape_id == "R07" else normalize_pmc_counters(None)

        records.append(build_parent_baseline_record(
            task_key="op02_f32_weekly_v2",
            parent_label="reduce_sum_fp32_b256_t128",
            dtype="float32",
            numeric_profile="F32-v1",
            reference_expr="torch.sum(x, dim=-1, keepdim=True)",
            source_sha256=reduce_src_sha,
            pci_bus_id=pci,
            shape_id=shape_id,
            dims=[m, n],
            normal_wall=summarize_samples(p_us),
            pytorch_wall=summarize_samples(r_us),
            hipprof_info=prof,
            elf_meta=elf_meta,
            pmc_info=pmc,
            min_bytes=m * n * 4 + m * 4,
            correctness={"passed": max_abs <= 1e-3, "max_abs_err": max_abs, "atol": 1e-3},
            aa_control={"aa_d": aa_d, "gate_g": max(0.03, 3.0 * aa_d)},
        ))

    # 2) MMAC64 & MMAC128 FP16->FP32->FP16 parents on 1024^3 and 2048^3
    mmac_configs = [
        ("mmac64", 1024, 64, 64, 32, 128, False),
        ("mmac128", 1024, 128, 128, 32, 256, True),
        ("mmac64", 2048, 64, 64, 32, 128, False),
        ("mmac128", 2048, 128, 128, 32, 256, True),
    ]
    for variant, size, tm, tn, tk, threads, swizzle in mmac_configs:
        a = torch.randn((size, size), device="cuda", dtype=torch.float16) * 0.1
        b = torch.randn((size, size), device="cuda", dtype=torch.float16) * 0.1
        fn = _build_mmac(size, size, size, tm, tn, tk, threads, swizzle)
        c_check = torch.empty((size, size), device="cuda", dtype=torch.float16)
        fn(a, b, c_check)
        ref_check = (a.float() @ b.float()).half()
        max_abs = float((c_check.float() - ref_check.float()).abs().max().item())

        def run_parent():
            c = torch.empty((size, size), device="cuda", dtype=torch.float16)
            fn(a, b, c)
            return c

        def run_ref():
            return torch.mm(a, b)

        aa1, aa2 = _time_pair(run_parent, run_parent)
        aa_s = statistics.median(aa1) / statistics.median(aa2)
        aa_d = max(aa_s, 1.0 / aa_s) - 1.0
        p_us, r_us = _time_pair(run_parent, run_ref)

        tag = f"{variant}_{size}"
        elf_meta = _inspect_compiled_elf(fn, out / "elf", tag)
        prof = _profile_subprocess(script_path, tag, out, with_pmc=False)
        prof["grid"] = [size // tn, size // tm, 1]
        prof["block"] = [threads, 1, 1]
        pmc = _profile_subprocess(script_path, tag, out, with_pmc=True) if tag == "mmac128_2048" else normalize_pmc_counters(None)

        records.append(build_parent_baseline_record(
            task_key="matmul_mmac_fp16",
            parent_label=f"{variant}_t{tm}x{tn}x{tk}_th{threads}{'_swz' if swizzle else ''}",
            dtype="float16_in_fp32_acc_fp16_out",
            numeric_profile="MMAC-F16-ACC32",
            reference_expr="correctness=(a.float()@b.float()).half(); timing=torch.mm(a,b)",
            source_sha256=mmac_src_sha,
            pci_bus_id=pci,
            shape_id=f"M{size}",
            dims=[size, size, size],
            normal_wall=summarize_samples(p_us),
            pytorch_wall=summarize_samples(r_us),
            hipprof_info=prof,
            elf_meta=elf_meta,
            pmc_info=pmc,
            min_bytes=3 * size * size * 2,
            correctness={"passed": max_abs <= 5e-3, "max_abs_err": max_abs, "atol": 5e-3},
            aa_control={"aa_d": aa_d, "gate_g": max(0.03, 3.0 * aa_d)},
        ))

    summary = {
        "schema_version": "week5-monday-parent-baselines-v1",
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "pci_bus_id": pci,
        "device_name": dev.get("name"),
        "records": records,
    }
    _save_json(out / "parent_baselines_monday.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-on-bw1000", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--profile-case", type=str, default=None)
    args = parser.parse_args(argv)
    if args.profile_case:
        return _run_profile_case(args.profile_case, args.repo_root)
    if args.run_on_bw1000:
        if args.out is None:
            raise SystemExit("--out is required with --run-on-bw1000")
        summary = run_on_bw1000(args.out, args.repo_root)
        print(json.dumps({
            "output": str((args.out / "parent_baselines_monday.json").resolve()),
            "pci_bus_id": summary["pci_bus_id"],
            "count": len(summary["records"]),
        }, ensure_ascii=False))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
