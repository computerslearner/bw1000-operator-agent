"""Repeatable BW1000 device, toolchain, skill, and ceiling environment checker.

Designed for Week 5 Monday hardware baseline capture and classmate reproduction.
Reuses ``runner.hardware.collect`` and ``optimization.hardware_snapshot`` without
modifying production deployment files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(DEFAULT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_REPO_ROOT))

from optimization.hardware_snapshot import normalize_hardware_record

ProbeRunner = Callable[[list[str]], dict[str, Any]]

DEFAULT_DRIVER_PROBES: tuple[tuple[str, list[str]], ...] = (
    ("hy-smi", ["hy-smi", "--showdriverversion"]),
    ("hydcu-sysfs", ["cat", "/sys/module/hydcu/version"]),
    ("amdgpu-sysfs", ["cat", "/sys/module/amdgpu/version"]),
    ("rocm-smi", ["rocm-smi", "--showdriverversion"]),
)

DEFAULT_COMPILE_FLAGS: dict[str, Any] = {
    "hipcc_probe_flags": ["--offload-arch=gfx936"],
    "tilelang_cmake_args": "-DUSE_CUDA=OFF -DUSE_ROCM=/opt/dtk -DUSE_HCU=ON; Release",
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


def default_probe_runner(argv: list[str], *, timeout_seconds: int = 10) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (FileNotFoundError, PermissionError, OSError, subprocess.TimeoutExpired) as exc:
        return {
            "command": list(argv),
            "status": "unavailable",
            "returncode": None,
            "stdout": "",
            "stderr": str(exc),
        }
    return {
        "command": list(argv),
        "status": "ok" if proc.returncode == 0 else "error",
        "returncode": proc.returncode,
        "stdout": (proc.stdout or "").strip(),
        "stderr": (proc.stderr or "").strip(),
    }


def probe_driver(runner: ProbeRunner) -> dict[str, Any]:
    attempts: list[dict[str, Any]] = []
    for label, argv in DEFAULT_DRIVER_PROBES:
        result = dict(runner(argv))
        result.setdefault("command", list(argv))
        result["probe"] = label
        attempts.append(result)
        stdout = str(result.get("stdout") or "").strip()
        if result.get("status") == "ok" and result.get("returncode") == 0 and stdout:
            return {
                "status": "available",
                "source": label,
                "value": stdout,
                "attempts": attempts,
            }
    return {
        "status": "unavailable",
        "source": None,
        "value": None,
        "attempts": attempts,
    }


def collect_skill_manifest(repo_root: Path) -> dict[str, Any]:
    skills_root = repo_root / ".agents" / "skills"
    manifest: dict[str, Any] = {}
    for skill_name in ("bw1000-operator-optimization", "bw1000-operator-profile"):
        skill_dir = skills_root / skill_name
        if not skill_dir.is_dir():
            manifest[skill_name] = {"present": False, "files": {}, "bundle_sha256": None}
            continue
        files: dict[str, str] = {}
        hasher = hashlib.sha256()
        for path in sorted(skill_dir.rglob("*.md")):
            rel = path.relative_to(skill_dir).as_posix()
            digest = _sha256_file(path)
            files[rel] = digest
            hasher.update(f"{rel}:{digest}\n".encode("utf-8"))
        manifest[skill_name] = {
            "present": True,
            "files": files,
            "bundle_sha256": hasher.hexdigest(),
        }
    return manifest


def audit_reference_limits(current_pci: str, limits_path: Path | None) -> dict[str, Any]:
    if limits_path is None or not limits_path.is_file():
        return {
            "limits_path": str(limits_path) if limits_path else None,
            "present": False,
            "pci_match": False,
            "pci_mismatch": False,
            "limits_reuse_allowed": False,
            "note": "reference limits.json not supplied or missing",
        }
    data = json.loads(limits_path.read_text(encoding="utf-8"))
    ref_pci = str(data.get("pci") or "").strip()
    match = bool(current_pci and ref_pci and current_pci.lower() == ref_pci.lower())
    fma = data.get("fma") if isinstance(data.get("fma"), Mapping) else {}
    copy = data.get("copy") if isinstance(data.get("copy"), Mapping) else {}
    return {
        "limits_path": str(limits_path),
        "limits_sha256": _sha256_file(limits_path),
        "present": True,
        "current_pci": current_pci,
        "reference_pci": ref_pci or None,
        "pci_match": match,
        "pci_mismatch": not match,
        "limits_reuse_allowed": match,
        "run": data.get("run"),
        "scope": data.get("scope"),
        "scalar_fp32_fma_tflops": fma.get("reference"),
        "effective_copy_gbps": copy.get("reference"),
        "cache_bytes": data.get("cache_bytes"),
        "dram_counter_bytes": data.get("dram_counter_bytes"),
        "note": (
            "same physical PCI; scalar FP32 FMA and effective copy limits may be reused "
            "as reference ceilings (do not equate scalar FP32 FMA ceiling with MMAC FP16 ceiling)"
            if match
            else "physical PCI differs from reference limits; do not reuse old-card ceilings as same-card measurements"
        ),
    }


def _git_info(repo_root: Path, runner: ProbeRunner) -> dict[str, Any]:
    head = runner(["git", "-C", str(repo_root), "rev-parse", "HEAD"])
    branch = runner(["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"])
    status = runner(["git", "-C", str(repo_root), "status", "--short"])
    return {
        "root": str(repo_root),
        "head": head.get("stdout") if head.get("returncode") == 0 else None,
        "branch": branch.get("stdout") if branch.get("returncode") == 0 else None,
        "dirty": bool((status.get("stdout") or "").strip()) if status.get("returncode") == 0 else None,
    }


def collect_environment(
    output_dir: Path,
    *,
    hardware_json: Path | None = None,
    reference_limits: Path | None = None,
    repo_root: Path | None = None,
    probe_runner: ProbeRunner | None = None,
) -> dict[str, Any]:
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = Path(repo_root).resolve() if repo_root is not None else DEFAULT_REPO_ROOT
    runner = probe_runner or default_probe_runner

    if hardware_json is not None:
        hw_path = Path(hardware_json).resolve()
        raw_hw = json.loads(hw_path.read_text(encoding="utf-8"))
        hw_sha = _sha256_file(hw_path)
    else:
        from runner.hardware import collect as collect_hardware

        probe_dir = out / "hardware_probe"
        raw_hw = collect_hardware(probe_dir)
        hw_path = probe_dir / "hardware.json"
        hw_sha = _sha256_file(hw_path)

    snapshot = normalize_hardware_record(
        raw_hw,
        source_path=str(hw_path),
        source_sha256=hw_sha,
    )
    snapshot_path = _save_json(out / "hardware_snapshot.json", snapshot)

    props = raw_hw.get("hip_properties") if isinstance(raw_hw.get("hip_properties"), Mapping) else {}
    identity_meta = snapshot.get("identity") if isinstance(snapshot.get("identity"), Mapping) else {}
    current_pci = str(identity_meta.get("pci_bus_id") or props.get("pci_bus_id") or "").strip()

    tools = raw_hw.get("tools") if isinstance(raw_hw.get("tools"), Mapping) else {}
    hipcc_stdout = (tools.get("hipcc") or {}).get("stdout") if isinstance(tools.get("hipcc"), Mapping) else None
    hipprof_stdout = (tools.get("hipprof") or {}).get("stdout") if isinstance(tools.get("hipprof"), Mapping) else None
    tilelang_git = (tools.get("tilelang_git") or {}).get("stdout") if isinstance(tools.get("tilelang_git"), Mapping) else None

    dynamic_raw = {
        "measured_dram_bytes": raw_hw.get("measured_dram_bytes"),
        "measured_occupancy": raw_hw.get("measured_occupancy"),
        "physical_register_liveness": raw_hw.get("physical_register_liveness"),
    }
    dynamic_status = {
        key: ("measured" if value is not None else "unknown")
        for key, value in dynamic_raw.items()
    }

    env_doc: dict[str, Any] = {
        "schema_version": "week5-env-v1",
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "os": platform.platform(),
        "python": raw_hw.get("python") or platform.python_version(),
        "visibility": {
            "HIP_VISIBLE_DEVICES": os.getenv("HIP_VISIBLE_DEVICES"),
            "ROCR_VISIBLE_DEVICES": os.getenv("ROCR_VISIBLE_DEVICES"),
            "CUDA_VISIBLE_DEVICES": os.getenv("CUDA_VISIBLE_DEVICES"),
        },
        "device": {
            "pci_bus_id": current_pci or None,
            "name": props.get("name") or identity_meta.get("product"),
            "arch": props.get("arch") or identity_meta.get("arch"),
            "compute_units": props.get("compute_units"),
            "wavefront_size": props.get("wavefront_size"),
            "max_threads_per_block": props.get("max_threads_per_block"),
            "max_threads_per_compute_unit": props.get("max_threads_per_compute_unit"),
            "shared_memory_per_block_bytes": props.get("shared_memory_per_block_bytes"),
            "shared_memory_per_compute_unit_bytes": props.get("shared_memory_per_compute_unit_bytes"),
            "registers_per_block": props.get("registers_per_block"),
            "device_memory_bytes": props.get("device_memory_bytes"),
            "device_clock_khz": props.get("device_clock_khz"),
            "memory_clock_khz": props.get("memory_clock_khz"),
            "memory_bus_width_bits": props.get("memory_bus_width_bits"),
        },
        "driver": probe_driver(runner),
        "toolchain": {
            "dtk_path": str(Path("/opt/dtk").resolve()) if Path("/opt/dtk").exists() else None,
            "hip_version": raw_hw.get("hip"),
            "dcc_hipcc_version": (hipcc_stdout or "").strip() or None,
            "hipprof_version": (hipprof_stdout or "").strip() or None,
            "compile_flags": dict(DEFAULT_COMPILE_FLAGS),
            "pytorch_version": raw_hw.get("torch"),
            "tilelang_git_commit": (tilelang_git or "").strip() or None,
        },
        "source": _git_info(root, runner),
        "skills": collect_skill_manifest(root),
        "hardware_probe": {
            "hardware_json": str(hw_path),
            "hardware_json_sha256": hw_sha,
            "hardware_snapshot_json": str(snapshot_path),
            "hardware_snapshot_sha256": _sha256_file(snapshot_path),
        },
        "ceiling_check": audit_reference_limits(current_pci, reference_limits),
        "dynamic_counters": {
            **dynamic_raw,
            "field_status": dynamic_status,
            "note": (
                "Dynamic hardware counters remain null/unknown unless validated by "
                "calibrated profiler measurements. Static VGPR/SGPR counts do not prove "
                "actual occupancy, and min-bytes/kernel-time is effective bandwidth only."
            ),
        },
        "load_window": raw_hw.get("load"),
    }
    _save_json(out / "environment.json", env_doc)
    return env_doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output directory for environment.json and hardware_snapshot.json")
    parser.add_argument("--hardware-json", type=Path, default=None, help="Existing runner.hardware hardware.json (if omitted, runs runner.hardware.collect)")
    parser.add_argument("--limits-json", type=Path, default=None, help="Reference week3 limits.json for PCI and ceiling audit")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT, help="Repository root containing .agents/skills")
    args = parser.parse_args(argv)
    doc = collect_environment(
        args.out,
        hardware_json=args.hardware_json,
        reference_limits=args.limits_json,
        repo_root=args.repo_root,
    )
    print(json.dumps({
        "environment_json": str((args.out / "environment.json").resolve()),
        "hardware_snapshot_json": str((args.out / "hardware_snapshot.json").resolve()),
        "pci_bus_id": doc["device"]["pci_bus_id"],
        "pci_match": doc["ceiling_check"]["pci_match"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
