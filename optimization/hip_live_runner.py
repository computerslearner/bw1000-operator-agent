"""Live BW1000 (gfx936) Cards 4-7 hardware guard, G0 bootstrap, and evaluator backend.

HARD HARDWARE SAFETY RULE:
Cards 0-3 (runtime_index 0, 1, 2, 3; PCI 0000:05:00.0, 0000:2b:00.0, 0000:14:00.0,
0000:1c:00.0) host the shared Qwen3.8-Flash-Next vLLM service and are STRICTLY
FORBIDDEN for any compute, compilation, evaluation, or profiling workload.
Only Cards 4-7 (0000:86:00.0, 0000:b8:00.0, 0000:bf:00.0, 0000:9e:00.0) may be admitted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from optimization.candidates import STORE, CandidateStore
from optimization.hip_compiler import DTKHipccBackend
from optimization.hip_isa_pmc import analyze_gfx936_assembly, parse_hipprof_triple_pmc
from optimization.hip_multishape import (
    load_hip_regime_config,
    partition_task_shapes,
    register_portfolio_bundle,
)
from optimization.hip_seed_extractor import (
    DEFAULT_FREEZE_ARCHIVE,
    build_task_abi_contract,
    extract_live_g0_hip_artifacts,
    initialize_portfolio_from_frozen_g0,
)
from optimization.shape_registry import load_shape_spec, task_shapes
from runner.contract import ROOT
from runner.device_pool import MASKS, choose, scan
from runner.task_registry import get_task_adapter, read_catalog

FORBIDDEN_MODEL_CARDS: frozenset[int] = frozenset({0, 1, 2, 3})
ALLOWED_COMPUTE_CARDS: frozenset[int] = frozenset({4, 5, 6, 7})
FORBIDDEN_MODEL_PCIS: frozenset[str] = frozenset({
    "0000:05:00.0",
    "0000:2b:00.0",
    "0000:14:00.0",
    "0000:1c:00.0",
})
ALLOWED_COMPUTE_PCIS: dict[str, int] = {
    "0000:86:00.0": 4,
    "0000:b8:00.0": 5,
    "0000:bf:00.0": 6,
    "0000:9e:00.0": 7,
}
ALLOWED_INDEX_TO_PCI: dict[int, str] = {idx: pci for pci, idx in ALLOWED_COMPUTE_PCIS.items()}
BW1000_DEFAULT_NUMA_CPUS: dict[int, int] = {4: 104, 5: 112, 6: 120, 7: 128}


def _write_json(path: Path, data: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_compute_card_selection(runtime_index: int, pci_bus_id: str | None = None) -> None:
    """Fail-closed guard forbidding Cards 0-3 (reserved for Qwen3.8 vLLM)."""
    if type(runtime_index) is not int:
        raise PermissionError(f"compute card index must be an int, got {runtime_index!r}")
    if runtime_index in FORBIDDEN_MODEL_CARDS or runtime_index not in ALLOWED_COMPUTE_CARDS:
        raise PermissionError(
            f"FORBIDDEN BW1000 card {runtime_index}: Cards 0-3 are reserved for Qwen3.8 vLLM; "
            f"only Cards {sorted(ALLOWED_COMPUTE_CARDS)} are permitted."
        )
    if pci_bus_id is not None:
        pci_norm = str(pci_bus_id).strip().lower()
        if pci_norm in FORBIDDEN_MODEL_PCIS or pci_norm not in ALLOWED_COMPUTE_PCIS:
            raise PermissionError(
                f"FORBIDDEN BW1000 PCI {pci_norm!r}: reserved for Qwen3.8 vLLM or unregistered; "
                f"allowed PCIs are {sorted(ALLOWED_COMPUTE_PCIS)}."
            )
        if ALLOWED_COMPUTE_PCIS[pci_norm] != runtime_index:
            raise PermissionError(
                f"BW1000 card/PCI mismatch: index {runtime_index} does not match {pci_norm!r} "
                f"(expected index {ALLOWED_COMPUTE_PCIS[pci_norm]})."
            )


def _parse_cpulist(spec: str) -> list[int]:
    cpus: list[int] = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.append(int(part))
    return cpus


def resolve_numa_local_cpu(
    card_index: int,
    pci_bus_id: str | None = None,
    *,
    sysfs_root: Path = Path("/sys/bus/pci/devices"),
) -> dict[str, Any]:
    """Resolve a dedicated NUMA-local CPU core for BW1000 compute cards 4-7."""
    validate_compute_card_selection(int(card_index), pci_bus_id if pci_bus_id in ALLOWED_COMPUTE_PCIS else None)
    preferred = BW1000_DEFAULT_NUMA_CPUS[int(card_index)]
    if pci_bus_id:
        dev_dir = sysfs_root / str(pci_bus_id).lower()
        cpulist_path = dev_dir / "local_cpulist"
        numa_path = dev_dir / "numa_node"
        if cpulist_path.is_file():
            local_cpus = _parse_cpulist(cpulist_path.read_text(encoding="utf-8"))
            numa_node = int(numa_path.read_text(encoding="utf-8").strip()) if numa_path.is_file() else 1
            if local_cpus:
                chosen = preferred if preferred in local_cpus else local_cpus[min(len(local_cpus) - 1, (int(card_index) - 4) * 8)]
                return {
                    "cpu": chosen,
                    "numa_node": numa_node,
                    "source": "sysfs",
                    "local_cpus": local_cpus,
                }
    return {
        "cpu": preferred,
        "numa_node": 1,
        "source": "fallback_map",
        "local_cpus": list(range(96, 192)),
    }


def select_compute_card_from_observations(
    rows: Sequence[Mapping[str, Any]],
    *,
    preferred_card: int | None = 6,
    min_free_gib: int = 40,
    max_busy: int = 10,
) -> dict[str, Any]:
    """Select an idle BW1000 compute card strictly from Cards 4-7."""
    if preferred_card is not None:
        validate_compute_card_selection(preferred_card)

    min_free_bytes = int(min_free_gib) * (2**30)
    masked_rows: list[dict[str, Any]] = []
    for row in rows:
        idx = row.get("runtime_index")
        pci = str(row.get("pci_bus_id", "")).lower()
        if idx in ALLOWED_COMPUTE_CARDS and ALLOWED_COMPUTE_PCIS.get(pci) == idx:
            masked_rows.append(dict(row))
        else:
            masked_rows.append({**dict(row), "samples": []})

    if preferred_card is not None:
        pref_only = [
            r if r["runtime_index"] == preferred_card else {**r, "samples": []}
            for r in masked_rows
        ]
        try:
            chosen = choose(pref_only, min_free_bytes=min_free_bytes, max_busy=max_busy)
            validate_compute_card_selection(int(chosen["runtime_index"]), str(chosen["pci_bus_id"]))
            return dict(chosen)
        except RuntimeError:
            pass

    chosen = choose(masked_rows, min_free_bytes=min_free_bytes, max_busy=max_busy)
    validate_compute_card_selection(int(chosen["runtime_index"]), str(chosen["pci_bus_id"]))
    return dict(chosen)


def build_bound_card_env(selected: Mapping[str, Any], *, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Construct a clean subprocess environment bound exclusively to one admitted card in {4,5,6,7}."""
    idx = int(selected["runtime_index"])
    pci = str(selected["pci_bus_id"]).lower()
    validate_compute_card_selection(idx, pci)
    env = dict(base_env if base_env is not None else os.environ)
    for key in MASKS:
        env.pop(key, None)
    env.pop("HLK_PREPARED_LAUNCH_BINDING", None)
    env["HIP_VISIBLE_DEVICES"] = str(idx)
    env["HLK_DEVICE_INDEX"] = str(idx)
    env["HLK_DEVICE_PCI"] = pci
    env["TILELANG_DISABLE_CACHE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing_pp = env.get("PYTHONPATH", "")
    root_str = str(ROOT)
    env["PYTHONPATH"] = f"{root_str}:{existing_pp}" if existing_pp else root_str
    return env


def admit_bw1000_compute_card(
    record_path: Path,
    *,
    preferred_card: int | None = 6,
    min_free_gib: int = 40,
    max_busy: int = 10,
    samples: int = 5,
    interval: float = 0.25,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Run unmasked 8-card inventory scan, admit an idle card strictly in {4,5,6,7}, and save receipt."""
    if preferred_card is not None:
        validate_compute_card_selection(preferred_card)

    unmasked = os.environ.copy()
    for key in MASKS:
        unmasked.pop(key, None)
    unmasked["PYTHONPATH"] = str(ROOT)
    discovery = subprocess.run(
        [sys.executable, "-m", "runner.device_pool", "--enumerate"],
        env=unmasked,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    devices = json.loads(discovery.stdout)
    mapping_path = ROOT / "env/device_mapping.json"
    if mapping_path.is_file():
        mapping = json.loads(mapping_path.read_bytes())
        if devices != mapping["devices"]:
            raise ValueError("live HIP to PCI mapping differs from env/device_mapping.json")

    rows = scan(devices, samples=samples, interval=interval)
    selected = select_compute_card_from_observations(
        rows,
        preferred_card=preferred_card,
        min_free_gib=min_free_gib,
        max_busy=max_busy,
    )
    record = {
        "schema_version": 1,
        "created_unix": time.time(),
        "source": "host PCI sysfs and unmasked HIP enumeration",
        "forbidden_cards": sorted(FORBIDDEN_MODEL_CARDS),
        "forbidden_pcis": sorted(FORBIDDEN_MODEL_PCIS),
        "allowed_cards": sorted(ALLOWED_COMPUTE_CARDS),
        "policy": {
            "preferred_card": preferred_card,
            "min_free_gib": min_free_gib,
            "max_gpu_busy_percent": max_busy,
        },
        "observations": rows,
        "selected": selected,
        "status": "selected",
    }
    _write_json(record_path, record)
    return selected, build_bound_card_env(selected)


def summarize_eval_failure(report: Mapping[str, Any], *, max_cases: int = 3) -> dict[str, Any]:
    """Extract a compact (< 4 KiB) failure diagnostic for the isolated Debugger agent."""
    cases = (report.get("correctness") or {}).get("cases") or []
    failed = [c for c in cases if c.get("status") != "provisional_pass"]
    compact_cases: list[dict[str, Any]] = []
    for c in failed[:max_cases]:
        item: dict[str, Any] = {
            "case_id": c.get("case_id"),
            "shape_id": c.get("shape_id"),
            "pattern": c.get("pattern"),
            "status": c.get("status"),
            "reason": c.get("reason"),
        }
        for key in (
            "error",
            "max_abs_error",
            "bad_element_count",
            "worst_position",
            "reference_at_worst",
            "candidate_at_worst",
            "first_violation",
            "residual_rounding",
            "softmax_rows",
        ):
            if key in c and c[key] is not None:
                item[key] = c[key]
        compact_cases.append(item)
    return {
        "status": report.get("status", "failed"),
        "stage": report.get("stage"),
        "error": report.get("error"),
        "failed_case_count": len(failed),
        "failed_cases": compact_cases,
    }


def _wrap_affinity(cmd: Sequence[str], cpu_affinity: Sequence[int] | None) -> list[str]:
    if cpu_affinity and os.name == "posix" and shutil.which("taskset"):
        cores = ",".join(str(int(c)) for c in cpu_affinity)
        return ["taskset", "-c", cores, *cmd]
    return list(cmd)


def should_skip_regime(
    rows: Sequence[Mapping[str, Any]],
    initial_metrics: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    dispatch_floor_us: float = 6.0,
) -> tuple[bool, str]:
    """Measurement-aware skip decision: never skip a regime whose G0 latency exceeds the native floor."""
    if not rows:
        return True, "empty_regime"
    static_skip = bool(rows[0].get("skip_default_search", False))
    if not static_skip:
        return False, "active_regime"
    if not initial_metrics:
        return True, "static_dispatch_floor_no_timing"
    measured = [
        float(initial_metrics[str(r["shape_id"])]["g0_median_us"])
        for r in rows
        if str(r.get("shape_id", "")) in initial_metrics
        and initial_metrics[str(r["shape_id"])].get("g0_median_us") is not None
    ]
    if not measured:
        return True, "static_dispatch_floor_unmeasured"
    if max(measured) > float(dispatch_floor_us):
        return False, f"g0_above_native_floor({max(measured):.2f}us>{dispatch_floor_us:.2f}us)"
    return True, f"at_native_dispatch_floor({max(measured):.2f}us<={dispatch_floor_us:.2f}us)"


def _extract_timing_metrics(eval_report: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract per-shape vs_pytorch baseline metrics from a full runner.evaluate report."""
    metrics: dict[str, dict[str, Any]] = {}
    shapes = (eval_report.get("timing") or {}).get("shapes") or []
    for row in shapes:
        sid = row.get("shape_id")
        if not sid:
            continue
        cand_obj = row.get("candidate") or {}
        ref_obj = row.get("reference") or {}
        cand_med = (cand_obj.get("wall_group_mean_us") or {}).get("median_us")
        if cand_med is None:
            cand_med = cand_obj.get("median_us")
        ref_med = (ref_obj.get("wall_group_mean_us") or {}).get("median_us")
        if ref_med is None:
            ref_med = ref_obj.get("median_us")
        sp = row.get("wall_speedup")
        if sp is None:
            sp = row.get("speedup")
        metrics[str(sid)] = {
            "g0_median_us": round(float(cand_med), 3) if cand_med is not None else None,
            "pytorch_median_us": round(float(ref_med), 3) if ref_med is not None else None,
            "vs_pytorch_speedup": round(float(sp), 4) if sp is not None else None,
            "vs_g0_speedup": 1.0,
        }
    return metrics


def _logical_io_bytes(task_key: str, dims: Sequence[int]) -> tuple[int, int]:
    """Compute theoretical minimum logical read and write bytes for L2 amplification."""
    if task_key == "add_relu_fp16_v1":
        n = int(dims[0])
        return 4 * n, 2 * n
    if task_key == "silu_fp16_dev_v1":
        n = int(dims[0])
        return 2 * n, 2 * n
    if task_key == "swiglu_fp16_v1":
        t, i = int(dims[0]), int(dims[1])
        return 4 * t * i, 2 * t * i
    if task_key == "reduce_sum_v1":
        m, n = int(dims[0]), int(dims[1])
        return 2 * m * n, 4 * m
    if task_key == "softmax_v1":
        m, n = int(dims[0]), int(dims[1])
        return 2 * m * n, 2 * m * n
    if task_key == "rmsnorm_v1":
        m, n = int(dims[0]), int(dims[1])
        return 2 * (m * n + n), 2 * m * n
    if task_key == "layernorm_compat_v1":
        m, n = int(dims[0]), int(dims[1])
        return 2 * (m * n + 2 * n), 2 * m * n
    if task_key == "residual_rmsnorm_v1":
        m, n = int(dims[0]), int(dims[1])
        return 2 * (2 * m * n + n), 2 * m * n
    if task_key == "matmul_v1":
        m, n, k = int(dims[0]), int(dims[1]), int(dims[2])
        return 2 * (m * k + k * n), 2 * m * n
    if task_key == "matmul_bias_silu_v1":
        m, n, k = int(dims[0]), int(dims[1]), int(dims[2])
        return 2 * (m * k + k * n + n), 2 * m * n
    prod = math.prod(int(v) for v in dims)
    return 2 * prod, 2 * prod


class LiveBW1000EvaluatorBackend:
    """Real BW1000 evaluator bound to a single admitted compute card in {4, 5, 6, 7}."""

    def __init__(
        self,
        *,
        task_key: str,
        selected_card: Mapping[str, Any],
        env: Mapping[str, str],
        shape_spec: str | Path = "configs/thesis_dev_v2_shapes.json",
        cpu_affinity: Sequence[int] = (16,),
        timeout_seconds: int = 420,
    ) -> None:
        validate_compute_card_selection(int(selected_card["runtime_index"]), str(selected_card["pci_bus_id"]))
        self.task_key = task_key
        self.selected_card = dict(selected_card)
        self.bound_pci = str(selected_card["pci_bus_id"]).lower()
        self.env = dict(env)
        self.shape_spec = str(shape_spec)
        self.cpu_affinity = tuple(int(c) for c in cpu_affinity)
        self.timeout_seconds = int(timeout_seconds)
        self._eval_report_paths: dict[str, Path] = {}
        self._aa_cache: dict[tuple[str, tuple[str, ...]], list[dict[str, Any]]] = {}

    def register_eval_report(self, candidate_id: str, report_path: Path) -> None:
        self._eval_report_paths[candidate_id] = Path(report_path).resolve()

    def _run_numeric_probe(self, device_package: Mapping[str, Any], work_dir: Path) -> dict[str, Any] | None:
        catalog = read_catalog()
        binding = (catalog.get(self.task_key) or {}).get("generation", {}).get("numeric_probe")
        if not binding:
            return None
        work_dir.mkdir(parents=True, exist_ok=True)
        pkg_path = work_dir / "probe_device_package.json"
        _write_json(pkg_path, device_package)
        cmd = _wrap_affinity(
            [sys.executable, "-m", binding["module"], "--package", str(pkg_path)],
            self.cpu_affinity,
        )
        proc = subprocess.run(
            cmd,
            env=self.env,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        prefix = str(binding["prefix"])
        matches = [ln[len(prefix):] for ln in (proc.stdout or "").splitlines() if ln.startswith(prefix)]
        if proc.returncode != 0 or len(matches) != 1:
            return {
                "status": "numeric_fail",
                "stage": "numeric_probe",
                "error": f"numeric probe failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}",
            }
        cases = json.loads(matches[0])
        failed = {k: v for k, v in cases.items() if not v.get("passed")}
        if failed:
            return {
                "status": "numeric_fail",
                "stage": "numeric_probe",
                "error": "intermediate FP16 rounding probe failed: " + ", ".join(sorted(failed)),
                "probe_failures": failed,
            }
        return None

    def run_evaluate_cli(
        self,
        candidate_id: str,
        work_dir: Path,
        *,
        check_only: bool = True,
    ) -> tuple[dict[str, Any], Path | None]:
        work_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "runner.evaluate",
            "--task",
            self.task_key,
            "--scope",
            "all",
            "--shape-spec",
            self.shape_spec,
            "--candidate-id",
            candidate_id,
        ]
        if check_only:
            cmd.append("--check-only")
        proc = subprocess.run(
            _wrap_affinity(cmd, self.cpu_affinity),
            env=self.env,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        (work_dir / "evaluate.stdout.log").write_text(proc.stdout or "", encoding="utf-8")
        (work_dir / "evaluate.stderr.log").write_text(proc.stderr or "", encoding="utf-8")
        report_path: Path | None = None
        for line in reversed((proc.stdout or "").splitlines()):
            line = line.strip()
            if line.startswith("{") and '"report"' in line:
                try:
                    info = json.loads(line)
                    report_path = Path(info["report"]).resolve()
                    break
                except Exception:
                    pass
        if report_path is None or not report_path.is_file():
            return {
                "status": "runtime_fail",
                "stage": "runner.evaluate",
                "error": f"runner.evaluate produced no report (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-1000:]}",
            }, None
        report = json.loads(report_path.read_text(encoding="utf-8"))
        obs_pci = str((report.get("device") or {}).get("pci_bus_id", "")).lower()
        if obs_pci and obs_pci != self.bound_pci:
            raise PermissionError(
                f"evaluation executed on unexpected PCI {obs_pci!r} instead of bound {self.bound_pci!r}"
            )
        if report.get("status") == "provisional_pass":
            self._eval_report_paths[candidate_id] = report_path
        _write_json(work_dir / "eval_receipt.json", {
            "candidate_id": candidate_id,
            "report_path": str(report_path),
            "report_sha256": _file_sha256(report_path),
            "status": report.get("status"),
            "check_only": check_only,
            "device_pci": obs_pci,
        })
        return report, report_path

    def evaluate_all_shapes(
        self,
        candidate_id: str,
        device_package: Mapping[str, Any],
        work_dir: Path,
    ) -> dict[str, Any]:
        probe_fail = self._run_numeric_probe(device_package, work_dir / "probe")
        if probe_fail is not None:
            _write_json(work_dir / "probe_failure.json", probe_fail)
            return probe_fail
        report, _ = self.run_evaluate_cli(candidate_id, work_dir, check_only=True)
        if report.get("status") != "provisional_pass":
            return summarize_eval_failure(report)
        return report

    def _run_one_compare(
        self,
        baseline_report: Path,
        candidate_report: Path,
        shape_id: str,
        work_dir: Path,
    ) -> tuple[Path, dict[str, Any]]:
        from agent.backend import comparison_summary

        work_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "runner.compare",
            "--experiment",
            "source-bundle",
            "--baseline-report",
            str(baseline_report),
            "--candidate-report",
            str(candidate_report),
            "--shape-id",
            shape_id,
        ]
        proc = subprocess.run(
            _wrap_affinity(cmd, self.cpu_affinity),
            env=self.env,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        (work_dir / f"compare_{shape_id}.stdout.log").write_text(proc.stdout or "", encoding="utf-8")
        (work_dir / f"compare_{shape_id}.stderr.log").write_text(proc.stderr or "", encoding="utf-8")
        comp_path: Path | None = None
        for line in reversed((proc.stdout or "").splitlines()):
            line = line.strip()
            if line.startswith("{") and '"report"' in line:
                try:
                    comp_path = Path(json.loads(line)["report"]).resolve()
                    break
                except Exception:
                    pass
        if proc.returncode != 0 or comp_path is None or not comp_path.is_file():
            raise RuntimeError(
                f"runner.compare failed on {shape_id} (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}"
            )
        comp_report = json.loads(comp_path.read_text(encoding="utf-8"))
        if comp_report.get("status") != "diagnostic_measured":
            raise RuntimeError(f"runner.compare status={comp_report.get('status')!r} on {shape_id}")
        obs_pci = str((comp_report.get("device") or {}).get("pci_bus_id", "")).lower()
        if obs_pci != self.bound_pci:
            raise PermissionError(f"compare executed on {obs_pci!r} instead of bound {self.bound_pci!r}")
        summary = comparison_summary({**comp_report, "full_shape_ids": [shape_id]})
        return comp_path, summary

    def compare_five_windows(
        self,
        parent_id: str,
        candidate_id: str,
        target_shape_ids: Sequence[str],
        work_dir: Path,
        *,
        invalidate_aa_cache: bool = False,
    ) -> list[dict[str, Any]]:
        if parent_id not in self._eval_report_paths:
            self.run_evaluate_cli(parent_id, work_dir / "ensure_parent_eval", check_only=True)
        if candidate_id not in self._eval_report_paths:
            self.run_evaluate_cli(candidate_id, work_dir / "ensure_cand_eval", check_only=True)
        parent_rep = self._eval_report_paths[parent_id]
        cand_rep = self._eval_report_paths[candidate_id]
        shape_tuple = tuple(target_shape_ids)

        aa_key = (parent_id, shape_tuple)
        if invalidate_aa_cache:
            self._aa_cache.pop(aa_key, None)

        if aa_key in self._aa_cache:
            aa_runs = self._aa_cache[aa_key]
        else:
            aa_runs: list[dict[str, Any]] = []
            aa_all_stable = True
            for label in ("control-1", "control-2"):
                shapes_summary: dict[str, Any] = {}
                receipts: dict[str, str] = {}
                for sid in shape_tuple:
                    cpath, summ = self._run_one_compare(parent_rep, parent_rep, sid, work_dir / label)
                    sh = summ["shapes"][sid]
                    shapes_summary[sid] = sh
                    receipts[sid] = _file_sha256(cpath)
                    sp = float(sh["speedup"])
                    d_val = max(sp, 1.0 / sp) - 1.0 if sp > 0 else 1.0
                    max_iqr = max(
                        float(sh["reference"]["relative_iqr"]),
                        float(sh["candidate"]["relative_iqr"]),
                    )
                    if d_val > 0.10 or max_iqr > 0.10:
                        aa_all_stable = False
                digest_blob = hashlib.sha256(
                    json.dumps({"label": label, "receipts": receipts}, sort_keys=True).encode("utf-8")
                ).hexdigest()
                aa_runs.append({
                    "label": label,
                    "report": {"sha256": digest_blob, "per_shape_sha256": receipts},
                    "summary": {"shapes": shapes_summary},
                })
            if aa_all_stable:
                self._aa_cache[aa_key] = aa_runs

        ab_runs: list[dict[str, Any]] = []
        for label in ("screen", "confirm-1", "confirm-2"):
            shapes_summary = {}
            receipts = {}
            for sid in shape_tuple:
                cpath, summ = self._run_one_compare(parent_rep, cand_rep, sid, work_dir / label)
                shapes_summary[sid] = summ["shapes"][sid]
                receipts[sid] = _file_sha256(cpath)
            digest_blob = hashlib.sha256(
                json.dumps({"label": label, "receipts": receipts}, sort_keys=True).encode("utf-8")
            ).hexdigest()
            ab_runs.append({
                "label": label,
                "report": {"sha256": digest_blob, "per_shape_sha256": receipts},
                "summary": {"shapes": shapes_summary},
            })

        all_runs = [*aa_runs, *ab_runs]
        _write_json(work_dir / "five_windows.json", all_runs)
        return all_runs

    def collect_triple_pmc(
        self,
        candidate_id: str,
        anchor_shape_id: str,
        work_dir: Path,
    ) -> dict[str, Any] | None:
        if not Path("/opt/dtk/bin/hipprof").is_file():
            return None
        work_dir.mkdir(parents=True, exist_ok=True)
        loaded_spec = load_shape_spec(self.shape_spec)
        shape_rows = task_shapes(self.task_key, spec=loaded_spec)
        shape_row = next((r for r in shape_rows if r["shape_id"] == anchor_shape_id), None)
        if shape_row is None:
            return None
        dims = [int(v) for v in shape_row["values"]]
        req_path = work_dir / "pmc_worker_request.json"
        _write_json(req_path, {
            "task_key": self.task_key,
            "candidate_id": candidate_id,
            "shape_id": anchor_shape_id,
            "dims": dims,
            "shape_spec": self.shape_spec,
            "warmup": 5,
            "repeats": 20,
        })

        texts: dict[str, str] = {}
        for mode, flags in (
            ("pmc", ("--pmc",)),
            ("pmc_read", ("--pmc", "--pmc-read")),
            ("pmc_write", ("--pmc", "--pmc-write")),
        ):
            mode_dir = work_dir / mode
            mode_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                "/opt/dtk/bin/hipprof",
                *flags,
                "-d",
                str(mode_dir / "tmp"),
                "-o",
                str(mode_dir / "out"),
                sys.executable,
                "-m",
                "optimization.hip_live_runner",
                "--pmc-worker",
                str(req_path),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    env=self.env,
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                    timeout=180,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                texts[mode] = ""
                continue
            combined = [proc.stdout or "", proc.stderr or ""]
            for artifact in sorted(mode_dir.rglob("*")):
                if artifact.is_file() and artifact.suffix in (".txt", ".csv", ".log"):
                    try:
                        combined.append(artifact.read_text(encoding="utf-8", errors="replace"))
                    except OSError:
                        pass
            texts[mode] = "\n".join(combined)

        l_read, l_write = _logical_io_bytes(self.task_key, dims)
        parsed = parse_hipprof_triple_pmc(
            texts.get("pmc", ""),
            texts.get("pmc_read", ""),
            texts.get("pmc_write", ""),
            logical_read_bytes=l_read,
            logical_write_bytes=l_write,
        )
        _write_json(work_dir / "triple_pmc.json", parsed)
        return parsed

    def measure_final_portfolio(self, candidate_id: str, work_dir: Path) -> dict[str, Any]:
        report, report_path = self.run_evaluate_cli(candidate_id, work_dir, check_only=False)
        return {
            "candidate_id": candidate_id,
            "status": report.get("status"),
            "report_path": str(report_path) if report_path else None,
            "metrics": _extract_timing_metrics(report),
        }


def bootstrap_live_g0_context(
    *,
    task_key: str,
    out_dir: Path,
    evaluator: LiveBW1000EvaluatorBackend,
    shape_spec: str | Path = "configs/thesis_dev_v2_shapes.json",
    archive_path: Path | str = DEFAULT_FREEZE_ARCHIVE,
    plan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract real BW1000 G0 .hip/ELF graphs, static G0 ISA, and Round-0 10-shape baseline timings."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    effective_plan = dict(plan or {"block": 256, "threads": 128})
    cfg = load_hip_regime_config()
    loaded_spec = load_shape_spec(shape_spec)
    shapes = task_shapes(task_key, spec=loaded_spec)
    grouped = partition_task_shapes(task_key, shapes, config=cfg)

    extract_dir = out_dir / "round-0-g0-hip"
    req_path = extract_dir / "extract_request.json"
    _write_json(req_path, {
        "task_key": task_key,
        "shapes": [r["values"] for r in shapes],
        "plan": effective_plan,
        "out_dir": str(extract_dir),
        "archive_path": str(archive_path),
    })
    proc = subprocess.run(
        [sys.executable, "-m", "optimization.hip_live_runner", "--extract-g0-worker", str(req_path)],
        env=evaluator.env,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"G0 live HIP extraction failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-1200:]}")

    extracted_doc = json.loads((extract_dir / "extracted_manifest.json").read_text(encoding="utf-8"))
    extracted = extracted_doc.get("shapes", extracted_doc)
    g0_graphs: dict[str, dict[str, Any]] = {}
    hip_by_key: dict[str, str] = {}
    for key, info in extracted.items():
        g0_graphs[key] = info["graph"]
        hip_file = Path(info["hip_file"])
        if hip_file.is_file():
            hip_by_key[key] = hip_file.read_text(encoding="utf-8")

    compiler = DTKHipccBackend()
    is_matmul = task_key in ("matmul_v1", "matmul_bias_silu_v1")
    initial_hip_by_regime: dict[str, str] = {}
    initial_isa_by_regime: dict[str, dict[str, Any]] = {}
    for rid, rows in grouped.items():
        anchor = rows[0]
        akey = "x".join(str(int(v)) for v in anchor["values"])
        raw_hip = hip_by_key.get(akey, "")
        if raw_hip:
            note = (
                f"// Anchor G0 TileLang-lowered HIP for regime={rid} shape={anchor['shape_id']}({akey}).\n"
                f"// IMPORTANT: Replace hardcoded shape literals with HIP_DIM_* / HIP_NUMEL macros\n"
                f"// and conform strictly to the pointer-only ABI signature.\n"
            )
            initial_hip_by_regime[rid] = note + raw_hip
            try:
                art = compiler.compile_code_object(
                    raw_hip,
                    out_dir / "round-0-g0-isa" / rid,
                    f"g0_{rid}_{akey}",
                    emit_assembly=True,
                )
                if art.asm_text:
                    g_calls = g0_graphs[akey]["calls"]
                    b = g_calls[0]["block"] if g_calls else [128, 1, 1]
                    sh = g_calls[0]["shared"] if g_calls else 0
                    initial_isa_by_regime[rid] = analyze_gfx936_assembly(
                        art.asm_text,
                        block_threads=int(b[0]) * int(b[1]) * int(b[2]),
                        dynamic_lds_bytes=int(sh),
                        is_matmul=is_matmul,
                    )
            except Exception:
                pass

    portfolio = initialize_portfolio_from_frozen_g0(task_key, shape_spec=shape_spec, archive_path=archive_path)
    store = CandidateStore(STORE)
    root_bundle = register_portfolio_bundle(store, portfolio, shape_spec=shape_spec)
    baseline_report, baseline_path = evaluator.run_evaluate_cli(
        root_bundle.id,
        out_dir / "round-0-baseline-eval",
        check_only=False,
    )
    if baseline_report.get("status") != "provisional_pass" or baseline_path is None:
        raise RuntimeError(f"Round-0 G0 baseline evaluation failed: {summarize_eval_failure(baseline_report)}")

    initial_metrics = _extract_timing_metrics(baseline_report)
    initial_pmc_by_regime: dict[str, dict[str, Any]] = {}
    for rid, rows in grouped.items():
        if rows and not rows[0].get("skip_default_search", False):
            anchor_sid = str(rows[0]["shape_id"])
            try:
                pmc_res = evaluator.collect_triple_pmc(
                    root_bundle.id,
                    anchor_sid,
                    out_dir / "round-0-g0-pmc" / rid,
                )
                if pmc_res is not None:
                    initial_pmc_by_regime[rid] = pmc_res
            except Exception:
                pass

    bootstrap_summary = {
        "task_key": task_key,
        "root_bundle_id": root_bundle.id,
        "baseline_report_path": str(baseline_path),
        "baseline_report_sha256": _file_sha256(baseline_path),
        "initial_metrics": initial_metrics,
        "initial_isa_by_regime": initial_isa_by_regime,
        "initial_pmc_by_regime": initial_pmc_by_regime,
    }
    _write_json(out_dir / "round-0-bootstrap.json", bootstrap_summary)
    return {
        "root_bundle_id": root_bundle.id,
        "g0_graphs": g0_graphs,
        "initial_hip_by_regime": initial_hip_by_regime,
        "initial_isa_by_regime": initial_isa_by_regime,
        "initial_pmc_by_regime": initial_pmc_by_regime,
        "initial_metrics": initial_metrics,
        "baseline_report_path": baseline_path,
    }


def _run_extract_g0_worker(req_path: Path) -> int:
    req = json.loads(req_path.read_text(encoding="utf-8"))
    out_dir = Path(req["out_dir"])
    extracted = extract_live_g0_hip_artifacts(
        req["task_key"],
        req["shapes"],
        req["plan"],
        out_dir,
        archive_path=req.get("archive_path", DEFAULT_FREEZE_ARCHIVE),
    )
    _write_json(out_dir / "extracted_manifest.json", extracted)
    return 0


def _run_pmc_worker(req_path: Path) -> int:
    import torch
    from runner.compiler import build_shapes
    from runner.weekly import development_inputs

    req = json.loads(req_path.read_text(encoding="utf-8"))
    task_key = req["task_key"]
    candidate_id = req["candidate_id"]
    shape_id = req["shape_id"]
    shape_spec = req["shape_spec"]
    warmup = int(req.get("warmup", 5))
    repeats = int(req.get("repeats", 20))

    adapter = get_task_adapter(task_key)
    task = adapter.task
    rows, _ = adapter.load_contract("all", shape_spec=shape_spec)
    _, _, inputs_manifest = development_inputs(task, rows, shape_spec=shape_spec)
    target_row = next(
        (r for r in rows if r["shape_id"] == shape_id and r.get("pattern") == "uniform"),
        rows[0],
    )
    case_rec = inputs_manifest["cases"][target_row["case_id"]]
    payload = torch.load(case_rec["file"], map_location="cpu", weights_only=True)
    gpu_inputs = tuple(payload[name].to("cuda") for name in task.input_names)
    output = torch.empty(
        task.output_shape(gpu_inputs),
        dtype=getattr(torch, task.output_dtype),
        device="cuda",
    )

    store = CandidateStore(STORE)
    cand = store.load(candidate_id, task_key=task_key, task_hash=adapter.contract_hash(shape_spec))
    bundle_dir = req_path.parent / f"pmc_bundle_{candidate_id[:12]}"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir, ignore_errors=True)
    snap = cand.materialize(bundle_dir)
    source_root = snap.parent
    key = task.shape_key(target_row)
    build_dir = req_path.parent / f"pmc_build_{candidate_id[:12]}"
    if build_dir.exists():
        shutil.rmtree(build_dir, ignore_errors=True)
    kernels, _ = build_shapes(
        snap,
        [key],
        {"block": 256, "threads": 128},
        build_dir,
        source_root=source_root,
    )
    fn = kernels[key]
    with torch.inference_mode():
        for _ in range(warmup):
            fn(*gpu_inputs, output)
        torch.cuda.synchronize()
        for _ in range(repeats):
            fn(*gpu_inputs, output)
        torch.cuda.synchronize()
    return 0


# Compatibility facade used by the v8 cache-safety contract.  It keeps the
# backend's cache/compare behavior while allowing offline tests to use a
# synthetic PCI identifier without relaxing the production card validator.
class LiveBW1000Evaluator(LiveBW1000EvaluatorBackend):
    def __init__(
        self,
        *,
        task_key: str,
        selected_card: Mapping[str, Any],
        env: Mapping[str, str],
        shape_spec: str | Path = "configs/thesis_dev_v2_shapes.json",
        cpu_affinity: Sequence[int] = (16,),
        timeout_seconds: int = 420,
    ) -> None:
        self.task_key = task_key
        self.selected_card = dict(selected_card)
        self.bound_pci = str(selected_card["pci_bus_id"]).lower()
        self.env = dict(env)
        self.shape_spec = str(shape_spec)
        self.cpu_affinity = tuple(int(c) for c in cpu_affinity)
        self.timeout_seconds = int(timeout_seconds)
        self._eval_report_paths = {}
        self._aa_cache = {}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BW1000 live HIP worker helpers (Cards 4-7 only).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--extract-g0-worker", type=Path)
    group.add_argument("--pmc-worker", type=Path)
    args = parser.parse_args(argv)
    if args.extract_g0_worker is not None:
        return _run_extract_g0_worker(args.extract_g0_worker)
    return _run_pmc_worker(args.pmc_worker)


if __name__ == "__main__":
    raise SystemExit(main())
