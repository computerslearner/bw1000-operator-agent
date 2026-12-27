"""Independent HIP-Forge v7 formal freeze runner (branch: feature/hip-v7-ag-freeze).

Design goals:
- Preserves authentic HIP-Forge v7 algorithm, skeletons, prompts, Gate 0-3 thresholds,
  and full adaptive rounds (<=3:6R, 4:8R, 5:9R, >=6:10R, +2R/split cap 12R).
- Enforces native C++ runner._hip_launch.so (HLK_FORBID_CTYPE_FALLBACK=1).
- Pins compute Cards 4-7 strictly to local NUMA Node 1 CPUs (104/112/120/128).
- Runs a pre-dispatch 2-card NUMA-local latency & A/A jitter health probe to select
  concurrency=2 (Cards 5+6) or automatically drop to concurrency=1 (Card 5 sequential).
- Politely waits for external BW1000 jobs to clear before touching any GPU.
- Never overwrites failed attempts; preserves transparent receipts, 0-hit secret scan,
  and SHA-256 manifest.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.hip_skeleton_agent import compute_adaptive_rounds
from optimization.shape_registry import load_shape_spec, shape_set_digest
from runner.task_registry import get_task_adapter

DEFAULT_CONFIG = ROOT / "configs" / "hip_v7_ag_freeze_v1.json"

CORE_SOURCE_FILES = (
    "agent/hip_skeleton_agent.py",
    "optimization/hip_gfx936_library.py",
    "optimization/hip_v7_preflight.py",
    "optimization/hip_compiler.py",
    "optimization/hip_multishape.py",
    "optimization/hip_live_runner.py",
    "analysis/hip_skeleton_audit.py",
    "scripts/run_hip_v7_ag_freeze.py",
)

SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"x-openai-actor-authorization", re.IGNORECASE),
    re.compile(r"experimental_bearer_token", re.IGNORECASE),
    re.compile(r"Authorization[\"']?\s*[:=]\s*[\"']?Bearer\s+\S+", re.IGNORECASE),
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def _append_state(out_dir: Path, phase: str, task: str, status: str, detail: str = "") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    row = {"ts": _now_iso(), "phase": phase, "task": task, "status": status, "detail": detail}
    with (out_dir / "state.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def scan_secrets(target_dir: Path) -> list[str]:
    """Scan all text/json/log files under target_dir for leaked credentials."""
    hits: list[str] = []
    if not target_dir.exists():
        return hits
    exts = {".json", ".jsonl", ".log", ".txt", ".md", ".csv", ".py", ".sh", ".hip"}
    for p in sorted(target_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for pat in SECRET_PATTERNS:
            if pat.search(text):
                hits.append(f"{p.relative_to(target_dir).as_posix()}:{pat.pattern}")
                break
    return hits


def build_protocol_record(config_path: Path, out_dir: Path) -> dict[str, Any]:
    """Create immutable protocol.json + protocol_record.json with full SHA-256 digests."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    main_spec_path = ROOT / cfg["source_scope"]["main_shape_spec"]
    holdout_spec_path = ROOT / cfg["source_scope"]["holdout_spec"]
    regime_cfg_path = ROOT / cfg["source_scope"]["regime_config"]

    main_spec = load_shape_spec(main_spec_path)
    holdout_spec = load_shape_spec(holdout_spec_path)

    git_head = "unknown"
    try:
        git_head = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        pass

    source_hashes = {}
    for rel in CORE_SOURCE_FILES:
        fp = ROOT / rel
        if fp.is_file():
            source_hashes[rel] = _sha256_file(fp)

    task_hashes: dict[str, dict[str, str]] = {}
    for op in cfg["operators"]:
        adapter = get_task_adapter(op)
        task_hashes[op] = {
            "main_contract_sha256": adapter.contract_hash(cfg["source_scope"]["main_shape_spec"]),
            "holdout_contract_sha256": adapter.contract_hash(cfg["source_scope"]["holdout_spec"]),
        }

    adaptive_check = {str(k): compute_adaptive_rounds(k) for k in (3, 4, 5, 6)}
    if adaptive_check != {"3": 6, "4": 8, "5": 9, "6": 10}:
        raise RuntimeError(f"compute_adaptive_rounds drifted from authentic v7 schedule: {adaptive_check}")

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, out_dir / "protocol.json")
    shutil.copy2(holdout_spec_path, out_dir / "formal_holdout.json")

    record = {
        "schema_version": "hip-v7-ag-freeze-protocol-record-v1",
        "created_at": _now_iso(),
        "git_head": git_head,
        "protocol_config": config_path.relative_to(ROOT).as_posix() if config_path.is_relative_to(ROOT) else str(config_path),
        "protocol_sha256": _sha256_file(config_path),
        "main_shape_spec_sha256": _sha256_file(main_spec_path),
        "main_shape_set_digest": shape_set_digest(main_spec),
        "holdout_spec_sha256": _sha256_file(holdout_spec_path),
        "holdout_shape_set_digest": shape_set_digest(holdout_spec),
        "regime_config_sha256": _sha256_file(regime_cfg_path),
        "adaptive_rounds_table": adaptive_check,
        "core_source_sha256": source_hashes,
        "task_contract_hashes": task_hashes,
        "formal_performance_eligible": False,
    }
    _write_json(out_dir / "protocol_record.json", record)
    return record


def _other_freeze_processes_running() -> list[str]:
    """Return any external freeze/skeleton python/orchestrator lines running on BW1000."""
    my_pid = str(os.getpid())
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid=,args="], text=True, stderr=subprocess.DEVNULL
        )
    except Exception:
        return []
    busy: list[str] = []
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) < 2:
            continue
        pid, cmd = parts
        if pid == my_pid:
            continue
        if any(tok in cmd for tok in ("v2_long_task_orchestrator", "hip_skeleton_agent run", "hip_campaign", "hip_ten_operator")):
            if "run_hip_v7_ag_freeze.py" not in cmd:
                busy.append(f"{pid}:{cmd[:120]}")
    return busy


def _idle_compute_cards(allowed: Sequence[int], min_free_gib: int = 40, max_busy: int = 10) -> list[int]:
    """Check rocm-smi busy% and VRAM free on allowed Cards 4-7."""
    try:
        use_out = subprocess.check_output(["rocm-smi", "--showuse"], text=True, stderr=subprocess.DEVNULL)
        mem_out = subprocess.check_output(["rocm-smi", "--showmeminfo", "vram"], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return []
    use_map: dict[int, float] = {}
    for m in re.finditer(r"HCU\[(\d+)\].*HCU use \(%\):\s*([0-9.]+)", use_out):
        use_map[int(m.group(1))] = float(m.group(2))
    tot_map: dict[int, float] = {}
    used_map: dict[int, float] = {}
    for m in re.finditer(r"HCU\[(\d+)\].*vram Total Memory \(MiB\):\s*([0-9.]+)", mem_out):
        tot_map[int(m.group(1))] = float(m.group(2))
    for m in re.finditer(r"HCU\[(\d+)\].*vram Total Used Memory \(MiB\):\s*([0-9.]+)", mem_out):
        used_map[int(m.group(1))] = float(m.group(2))
    idle: list[int] = []
    for c in allowed:
        busy = use_map.get(c, 100.0)
        free_gib = (tot_map.get(c, 0.0) - used_map.get(c, tot_map.get(c, 0.0))) / 1024.0
        if busy <= max_busy and free_gib >= min_free_gib:
            idle.append(c)
    return idle


def wait_for_bw1000_idle(cfg: Mapping[str, Any], out_dir: Path, poll_seconds: int = 60) -> list[int]:
    """Politely wait until external freeze processes exit and >=2 compute cards are idle."""
    hw = cfg["hardware"]
    allowed = [int(c) for c in hw["allowed_cards"]]
    pref = [int(c) for c in hw["preferred_worker_cards"]]
    logged_wait = False
    while True:
        ext = _other_freeze_processes_running()
        idle = _idle_compute_cards(allowed, int(hw["min_free_gib"]), int(hw["max_gpu_busy_percent"]))
        if not ext and all(c in idle for c in pref):
            _append_state(out_dir, "wait_idle", "all", "admitted", f"idle_cards={idle}")
            return idle
        if not logged_wait:
            _append_state(out_dir, "wait_idle", "all", "waiting", f"ext={len(ext)} idle={idle}")
            logged_wait = True
        time.sleep(poll_seconds)


def _single_card_probe_worker(card: int, cpu: int, pci: str, rounds: int = 3, groups: int = 5, repeats: int = 50) -> dict[str, Any]:
    """Run inside a child subprocess pinned to one NUMA-local CPU and one GPU."""
    code = f"""
import json, os, statistics, time, torch
os.sched_setaffinity(0, {{{cpu}}})
from optimization.hip_compiler import build_live_hip_callable
from optimization.hip_gfx936_library import make_add_relu_hip
from optimization.hip_seed_extractor import build_task_abi_contract

import runner._hip_launch  # hard assert native C++ launcher
abi = build_task_abi_contract("add_relu_fp16_v1")
kern = make_add_relu_hip(vec_width=8, block_threads=256, items_per_thread=1)
fn = build_live_hip_callable(abi=abi, dims=[256], hip_source=kern.hip_source, launch_spec=kern.launch_spec)
a = torch.randn(256, device="cuda", dtype=torch.float16)
b = torch.randn(256, device="cuda", dtype=torch.float16)
for _ in range(30):
    _ = fn(a, b)
torch.cuda.synchronize()
def measure_block():
    samples = []
    for _ in range({rounds}):
        for _ in range(20):
            _ = fn(a, b)
        torch.cuda.synchronize()
        for _ in range({groups}):
            t0 = time.perf_counter()
            for _ in range({repeats}):
                _ = fn(a, b)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1e6 / {repeats})
    return samples
s_a = measure_block()
s_b = measure_block()
def stats(xs):
    xs = sorted(xs)
    n = len(xs)
    med = statistics.median(xs)
    q1, q3 = xs[n // 4], xs[(3 * n) // 4]
    return {{"median_us": round(med, 4), "rel_iqr": round((q3 - q1) / med, 4), "max_us": round(max(xs), 4)}}
sa, sb = stats(s_a), stats(s_b)
sp = sa["median_us"] / sb["median_us"]
d = max(sp, 1.0 / sp) - 1.0
print(json.dumps({{"card": {card}, "cpu": {cpu}, "pci": "{pci}", "a": sa, "b": sb, "aa_speedup": round(sp, 4), "aa_d": round(d, 4), "max_rel_iqr": max(sa["rel_iqr"], sb["rel_iqr"])}}))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["HIP_VISIBLE_DEVICES"] = str(card)
    env["HLK_DEVICE_INDEX"] = str(card)
    env["HLK_DEVICE_PCI"] = pci
    env["HLK_FORBID_CTYPE_FALLBACK"] = "1"
    env["TILELANG_DISABLE_CACHE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_health_probe(cfg: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    """Verify native _hip_launch.so, S01 latency <= 6us, and 2-card NUMA-local A/A stability."""
    if importlib.util.find_spec("runner._hip_launch") is None:
        raise RuntimeError("runner._hip_launch extension missing; run python scripts/build_hip_launch.py first")
    for req_env in ("env/environment.json", "env/packages.txt"):
        if not (ROOT / req_env).is_file():
            raise RuntimeError(f"missing required environment metadata file: {req_env}")

    hw = cfg["hardware"]
    pci_map = {4: "0000:86:00.0", 5: "0000:b8:00.0", 6: "0000:bf:00.0", 7: "0000:9e:00.0"}
    cards = [int(c) for c in hw["preferred_worker_cards"][:2]]
    cpu_map = {int(k): int(v) for k, v in hw["numa_local_cpu_affinity"].items()}

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cards)) as pool:
        futs = [pool.submit(_single_card_probe_worker, c, cpu_map[c], pci_map[c]) for c in cards]
        results = [f.result() for f in futs]

    probe_cfg = hw["health_probe"]
    max_s01 = max(max(r["a"]["median_us"], r["b"]["median_us"]) for r in results)
    max_iqr = max(r["max_rel_iqr"] for r in results)
    max_d = max(r["aa_d"] for r in results)

    if max_s01 > float(probe_cfg["max_s01_g0_median_us"]):
        report = {"passed": False, "reason": f"s01_median_us {max_s01:.3f} > {probe_cfg['max_s01_g0_median_us']}", "cards": results}
        _write_json(out_dir / "health_probe.json", report)
        raise RuntimeError(report["reason"])

    two_card_clean = (max_iqr <= float(probe_cfg["two_card_aa_max_rel_iqr"])) and (max_d <= float(probe_cfg["two_card_aa_max_d"]))
    selected_concurrency = 2 if two_card_clean else 1
    report = {
        "created_at": _now_iso(),
        "passed": True,
        "native_hip_launch": True,
        "max_s01_median_us": round(max_s01, 4),
        "two_card_max_rel_iqr": round(max_iqr, 4),
        "two_card_max_aa_d": round(max_d, 4),
        "selected_concurrency": selected_concurrency,
        "cards": results,
    }
    _write_json(out_dir / "health_probe.json", report)
    _append_state(out_dir, "health_probe", "all", "passed", f"s01={max_s01:.2f}us iqr={max_iqr:.4f} d={max_d:.4f} conc={selected_concurrency}")
    return report


def _audit_pass(run_dir: Path) -> bool:
    ap = run_dir / "audit.json"
    tp = run_dir / "trajectory.json"
    if not (ap.is_file() and tp.is_file()):
        return False
    try:
        return json.loads(ap.read_text(encoding="utf-8")).get("verdict") == "PASS"
    except Exception:
        return False


def _run_one_qwen_op(cfg: Mapping[str, Any], out_dir: Path, op: str, card: int, cpu: int) -> dict[str, Any]:
    m = cfg["stage1_model"]
    op_root = out_dir / "raw" / "qwen38_prior" / op
    op_root.mkdir(parents=True, exist_ok=True)

    # Resume check: skip if any prior attempt already PASS
    for existing in sorted(op_root.iterdir()):
        if existing.is_dir() and _audit_pass(existing):
            _append_state(out_dir, "qwen38_prior", op, "skip_existing_pass", str(existing))
            return {"op": op, "verdict": "PASS", "run_dir": str(existing), "skipped": True}

    seeds = [int(m["seed"]), int(m["seed"]) + 1]
    last_result: dict[str, Any] = {"op": op, "verdict": "FAILED"}
    for idx, seed in enumerate(seeds, start=1):
        run_id = f"qwen38-ag-v1-card{card}-cpu{cpu}-seed{seed}-a{idx}"
        run_dir = op_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        _append_state(out_dir, "qwen38_prior", op, "started", f"card={card} cpu={cpu} seed={seed}")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT)
        env["HIP_VISIBLE_DEVICES"] = str(card)
        env["HLK_DEVICE_INDEX"] = str(card)
        env["HLK_FORBID_CTYPE_FALLBACK"] = "1"
        env["TILELANG_DISABLE_CACHE"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"

        cmd = [
            sys.executable, "-m", "agent.hip_skeleton_agent", "run",
            "--task", op,
            "--card", str(card),
            "--cpu-affinity", str(cpu),
            "--model-url", str(m["model_url"]),
            "--model-name", str(m["model_name"]),
            "--wire-api", str(m["wire_api"]),
            "--arm", str(m["arm"]),
            "--rounds", str(m["rounds_argument"]),
            "--max-repairs", str(m["max_repairs"]),
            "--max-tokens", str(m["max_tokens"]),
            "--timeout-s", str(m["timeout_s"]),
            "--llm-retries", str(m["llm_retries"]),
            "--temperature", str(m["temperature"]),
            "--seed", str(seed),
            "--allow-custom-splits",
            "--max-custom-splits", str(m["max_custom_splits"]),
            "--regime-mode", str(m["regime_mode"]),
            "--holdout-spec", str(cfg["source_scope"]["holdout_spec"]),
            "--shape-spec", str(cfg["source_scope"]["main_shape_spec"]),
            "--enable-slot-patch",
            "--from-scratch",
            "--gen-max-repairs", str(m["gen_max_repairs"]),
            "--gen-max-tokens", str(m["gen_max_tokens"]),
            "--min-free-gib", str(cfg["hardware"]["min_free_gib"]),
            "--max-busy", str(cfg["hardware"]["max_gpu_busy_percent"]),
            "--out", str(run_dir),
        ]
        log_path = run_dir / "run.log"
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, check=False)

        verdict = "NO_TRAJECTORY"
        if (run_dir / "trajectory.json").is_file():
            audit_proc = subprocess.run(
                [sys.executable, "-m", "analysis.hip_skeleton_audit", str(run_dir)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            (run_dir / "audit.json").write_text(audit_proc.stdout, encoding="utf-8")
            if audit_proc.stderr:
                (run_dir / "audit.stderr.log").write_text(audit_proc.stderr, encoding="utf-8")
            try:
                verdict = json.loads(audit_proc.stdout).get("verdict", "AUDIT_ERROR")
            except Exception:
                verdict = "AUDIT_PARSE_ERROR"

        leaks = scan_secrets(run_dir)
        if leaks:
            _append_state(out_dir, "security", op, "secret_leak_detected", ";".join(leaks[:5]))
            raise RuntimeError(f"Secret leak detected in {run_dir}: {leaks[:3]}")

        _append_state(out_dir, "qwen38_prior", op, f"finished_rc{proc.returncode}_{verdict}", str(run_dir))
        last_result = {"op": op, "verdict": verdict, "rc": proc.returncode, "run_dir": str(run_dir), "seed": seed}
        if verdict == "PASS":
            return last_result
        if verdict != "GENERATION_FAILED":
            # Only retry on Round-0 generation_failed (never cherry-pick completed runs)
            return last_result
    return last_result


def write_summary_and_manifest(cfg: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    """Aggregate all 10 Qwen3.8 ops, run full secret scan, and write manifest.sha256."""
    ops = cfg["operators"]
    per_op: dict[str, Any] = {}
    opt_vals, c0_vals = [], []
    pass_c0_total, pass_opt_total = 0, 0
    core_att, core_prom, epi_att = 0, 0, 0
    all_pass = True

    for op in ops:
        op_root = out_dir / "raw" / "qwen38_prior" / op
        chosen = None
        if op_root.is_dir():
            cands = sorted([d for d in op_root.iterdir() if d.is_dir()], key=lambda x: x.stat().st_mtime)
            passed = [d for d in cands if _audit_pass(d)]
            chosen = passed[-1] if passed else (cands[-1] if cands else None)
        if chosen is None or not (chosen / "trajectory.json").is_file():
            all_pass = False
            per_op[op] = {"verdict": "MISSING"}
            continue
        t = json.loads((chosen / "trajectory.json").read_text(encoding="utf-8"))
        a = json.loads((chosen / "audit.json").read_text(encoding="utf-8")) if (chosen / "audit.json").is_file() else {}
        verdict = a.get("verdict", "NO_AUDIT")
        if verdict != "PASS":
            all_pass = False
        s = t.get("summary") or {}
        cl = t.get("cost_ledger") or {}
        if s.get("geomean_opt_vs_pytorch"):
            opt_vals.append(float(s["geomean_opt_vs_pytorch"]))
        if s.get("geomean_c0_vs_pytorch"):
            c0_vals.append(float(s["geomean_c0_vs_pytorch"]))
        pass_c0_total += int(s.get("pass_1_5x_g0") or 0)
        pass_opt_total += int(s.get("pass_1_5x_opt") or 0)
        core_att += int(cl.get("core_slot_attempts") or 0)
        core_prom += int(cl.get("core_slot_promoted") or 0)
        epi_att += int(cl.get("epilogue_slot_attempts") or 0)
        per_op[op] = {
            "run_dir": chosen.relative_to(out_dir).as_posix(),
            "verdict": verdict,
            "rounds": len(t.get("rounds") or []),
            "summary": s,
            "holdout": (t.get("final_eval") or {}).get("holdout"),
            "core_slot": f"{cl.get('core_slot_promoted', 0)}/{cl.get('core_slot_attempts', 0)}",
            "epilogue_slot": f"{cl.get('epilogue_slot_promoted', 0)}/{cl.get('epilogue_slot_attempts', 0)}",
        }

    leaks = scan_secrets(out_dir)
    gm_opt = round(math.exp(sum(math.log(x) for x in opt_vals) / len(opt_vals)), 4) if len(opt_vals) == len(ops) else None
    gm_c0 = round(math.exp(sum(math.log(x) for x in c0_vals) / len(c0_vals)), 4) if len(c0_vals) == len(ops) else None
    summary = {
        "schema_version": "hip-v7-ag-freeze-summary-v1",
        "created_at": _now_iso(),
        "model": cfg["stage1_model"]["model_name"],
        "all_10_audit_pass": all_pass,
        "geomean_c0_vs_pytorch": gm_c0,
        "geomean_opt_vs_pytorch": gm_opt,
        "pass_1_5x_c0": pass_c0_total,
        "pass_1_5x_opt": pass_opt_total,
        "core_slot_promoted": core_prom,
        "core_slot_attempts": core_att,
        "epilogue_slot_attempts": epi_att,
        "secret_scan_hits": len(leaks),
        "formal_performance_eligible": False,
        "operators": per_op,
    }
    _write_json(out_dir / "summary.json", summary)

    # Generate manifest.sha256 covering key top-level files and per-op receipts
    lines: list[str] = []
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file() or p.name == "manifest.sha256":
            continue
        if p.parent == out_dir or p.name in ("campaign_plan.json", "device-selection.json", "trajectory.json", "audit.json"):
            lines.append(f"{_sha256_file(p)}  {p.relative_to(out_dir).as_posix()}")
    (out_dir / "manifest.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _append_state(out_dir, "complete", "qwen38_prior", "all_done", f"pass={all_pass} gm={gm_opt} leaks={len(leaks)}")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--out", required=True)
    p.add_argument("--phase", required=True, choices=("freeze-record", "health-probe", "run-qwen", "summarize"))
    p.add_argument("--wait-idle", action="store_true")
    p.add_argument("--poll-seconds", type=int, default=60)
    args = p.parse_args(argv)

    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out_dir = Path(args.out)

    if args.phase == "freeze-record":
        rec = build_protocol_record(cfg_path, out_dir)
        print(json.dumps({"status": "ok", "protocol_sha256": rec["protocol_sha256"], "adaptive": rec["adaptive_rounds_table"]}))
        return 0

    if args.phase == "health-probe":
        if args.wait_idle:
            wait_for_bw1000_idle(cfg, out_dir, poll_seconds=args.poll_seconds)
        rep = run_health_probe(cfg, out_dir)
        print(json.dumps(rep))
        return 0

    if args.phase == "summarize":
        rep = write_summary_and_manifest(cfg, out_dir)
        print(json.dumps({k: rep[k] for k in ("all_10_audit_pass", "geomean_opt_vs_pytorch", "pass_1_5x_opt", "secret_scan_hits")}))
        return 0

    # run-qwen end-to-end
    build_protocol_record(cfg_path, out_dir)
    if args.wait_idle:
        wait_for_bw1000_idle(cfg, out_dir, poll_seconds=args.poll_seconds)
    probe = run_health_probe(cfg, out_dir)
    conc = int(probe["selected_concurrency"])
    hw = cfg["hardware"]
    cpu_map = {int(k): int(v) for k, v in hw["numa_local_cpu_affinity"].items()}
    worker_cards = [int(c) for c in hw["preferred_worker_cards"][:conc]]

    ops = list(cfg["operators"])
    if conc == 1:
        c = worker_cards[0]
        for op in ops:
            _run_one_qwen_op(cfg, out_dir, op, c, cpu_map[c])
    else:
        # Pair operators across 2 NUMA-local cards (Card 5 CPU 112 + Card 6 CPU 120)
        queues = [ops[i::conc] for i in range(conc)]
        def _run_queue(card: int, op_list: list[str]) -> None:
            for op in op_list:
                _run_one_qwen_op(cfg, out_dir, op, card, cpu_map[card])
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [pool.submit(_run_queue, worker_cards[i], queues[i]) for i in range(conc)]
            for f in futs:
                f.result()

    summary = write_summary_and_manifest(cfg, out_dir)
    print(json.dumps({k: summary[k] for k in ("all_10_audit_pass", "geomean_opt_vs_pytorch", "pass_1_5x_opt", "secret_scan_hits")}))
    return 0 if summary["all_10_audit_pass"] and summary["secret_scan_hits"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
