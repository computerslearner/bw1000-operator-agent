"""Qwen-only HIP-Forge v8 staged campaign orchestrator.

Every stage is resumable.  GPU work is fail-closed on the native launcher,
local NUMA affinity, and the Qwen-only model policy.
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

DEFAULT_CONFIG = ROOT / "configs" / "hip_v8_qwen_freeze_v1.json"
PCI_BY_CARD = {4: "0000:86:00.0", 5: "0000:b8:00.0", 6: "0000:bf:00.0", 7: "0000:9e:00.0"}
SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"x-openai-actor-authorization", re.IGNORECASE),
    re.compile(r"experimental_bearer_token", re.IGNORECASE),
    re.compile(r"Authorization[\"']?\s*[:=]\s*[\"']?Bearer\s+\S+", re.IGNORECASE),
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
    """Scan receipts without treating ordinary sk_ slot names as credentials."""
    hits: list[str] = []
    exts = {".json", ".jsonl", ".log", ".txt", ".md", ".csv", ".py", ".sh", ".hip"}
    if not target_dir.exists():
        return hits
    for path in sorted(target_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if any(pattern.search(text) for pattern in SECRET_PATTERNS):
            hits.append(str(path.relative_to(target_dir)).replace("\\", "/"))
    return hits


def validate_qwen_only(cfg: Mapping[str, Any]) -> None:
    model = cfg.get("model") or {}
    base_url = str(model.get("base_url", ""))
    name = str(model.get("name", ""))
    allowed = str(cfg.get("allowed_model_only", "Qwen3.8-Flash-Next"))
    if not base_url.startswith("http://127.0.0.1:") or "gpt" in name.lower() or name != allowed:
        raise ValueError("v8 Qwen-only runner forbids external/GPT models")
    if not bool(cfg.get("forbid_external_api", True)):
        raise ValueError("v8 Qwen-only runner forbids external/GPT models")


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def build_protocol_record(config_path: Path, out_dir: Path) -> dict[str, Any]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    validate_qwen_only(cfg)
    main_path = _resolve_path(cfg["source_scope"]["main_shape_spec"])
    holdout_path = _resolve_path(cfg["source_scope"]["holdout_spec"])
    regime_path = _resolve_path(cfg["source_scope"]["regime_config"])
    main_spec = load_shape_spec(main_path)
    holdout_spec = load_shape_spec(holdout_path)
    adaptive = {str(k): compute_adaptive_rounds(k) for k in (3, 4, 5, 6)}
    if adaptive != {"3": 6, "4": 8, "5": 9, "6": 10}:
        raise RuntimeError(f"compute_adaptive_rounds drifted: {adaptive}")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, out_dir / "protocol.json")
    shutil.copy2(holdout_path, out_dir / "formal_holdout.json")
    try:
        head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        head = "unknown"
    record = {
        "schema_version": "hip-v8-qwen-freeze-protocol-record-v1",
        "created_at": _now_iso(),
        "git_head": head,
        "protocol_sha256": _sha256_file(config_path),
        "main_shape_spec_sha256": _sha256_file(main_path),
        "main_shape_set_digest": shape_set_digest(main_spec),
        "holdout_spec_sha256": _sha256_file(holdout_path),
        "holdout_shape_set_digest": shape_set_digest(holdout_spec),
        "regime_config_sha256": _sha256_file(regime_path) if regime_path.is_file() else None,
        "adaptive_rounds_table": adaptive,
        "rounds_argument": int(cfg["campaign_flags"]["rounds"]),
        "adaptive_rounds_semantics": "--rounds 0 selects the registered v7 adaptive schedule",
        "formal_performance_eligible": False,
    }
    _write_json(out_dir / "protocol_record.json", record)
    return record


def _external_busy() -> list[str]:
    try:
        lines = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True, stderr=subprocess.DEVNULL).splitlines()
    except Exception:
        return []
    me = str(os.getpid())
    tokens = ("v2_long_task_orchestrator", "run_hip_v7_ag_freeze", "hip_skeleton_agent run", "hip_campaign", "hip_ten_operator")
    result = []
    for line in lines:
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0] != me and any(token in parts[1] for token in tokens):
            result.append(line.strip())
    return result


def _idle_cards(cfg: Mapping[str, Any]) -> list[int]:
    hw = cfg["hardware_policy"]
    try:
        use = subprocess.check_output(["rocm-smi", "--showuse"], text=True, stderr=subprocess.DEVNULL)
        mem = subprocess.check_output(["rocm-smi", "--showmeminfo", "vram"], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return []
    use_map = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"HCU\[(\d+)\].*HCU use \(%\):\s*([0-9.]+)", use)}
    total = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"HCU\[(\d+)\].*vram Total Memory \(MiB\):\s*([0-9.]+)", mem)}
    used = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"HCU\[(\d+)\].*vram Total Used Memory \(MiB\):\s*([0-9.]+)", mem)}
    return [
        card for card in hw["allowed_cards"]
        if use_map.get(int(card), 100.0) <= int(hw["max_busy_percent"])
        and (total.get(int(card), 0.0) - used.get(int(card), total.get(int(card), 0.0))) / 1024.0 >= int(hw["min_free_gib"])
    ]


def wait_for_idle(out_dir: Path, cfg: Mapping[str, Any] | None = None, poll_seconds: int = 60) -> list[int]:
    cfg = cfg or {"hardware_policy": {"allowed_cards": [4, 5, 6, 7], "preferred_probe_cards": [5, 6], "min_free_gib": 40, "max_busy_percent": 10}}
    preferred = [int(c) for c in cfg["hardware_policy"].get("preferred_probe_cards", [5, 6])]
    while True:
        busy = _external_busy()
        idle = _idle_cards(cfg)
        # On a development host without rocm-smi, process quiescence is still observable.
        admitted = not busy and (not idle or all(card in idle for card in preferred))
        if admitted:
            _append_state(out_dir, "wait_idle", "all", "admitted", f"idle_cards={idle}")
            return idle
        _append_state(out_dir, "wait_idle", "all", "waiting", f"external={len(busy)} idle_cards={idle}")
        time.sleep(poll_seconds)


def _probe_card(card: int, cpu: int, rounds: int = 3, groups: int = 5, repeats: int = 50) -> dict[str, Any]:
    """Run native add+ReLU S01 A/A timing in a process pinned to one CPU and card."""
    code = f'''import json, os, statistics, time, torch
os.sched_setaffinity(0, {{{cpu}}})
import runner._hip_launch
from optimization.hip_compiler import build_live_hip_callable
from optimization.hip_gfx936_library import make_add_relu_hip
from optimization.hip_seed_extractor import build_task_abi_contract
abi = build_task_abi_contract("add_relu_fp16_v1")
k = make_add_relu_hip(vec_width=8, block_threads=256, items_per_thread=1)
fn = build_live_hip_callable(abi=abi, dims=[256], hip_source=k.hip_source, launch_spec=k.launch_spec)
a = torch.randn(256, device="cuda", dtype=torch.float16); b = torch.randn(256, device="cuda", dtype=torch.float16)
out = torch.empty_like(a)
for _ in range(30): fn(a, b, out)
torch.cuda.synchronize()
def measure():
    xs = []
    for _ in range({rounds}):
        for _ in range(20): fn(a, b, out)
        torch.cuda.synchronize()
        for _ in range({groups}):
            t = time.perf_counter()
            for _ in range({repeats}): fn(a, b, out)
            torch.cuda.synchronize()
            xs.append((time.perf_counter() - t) * 1e6 / {repeats})
    return xs
def stat(xs):
    xs = sorted(xs); n = len(xs); med = statistics.median(xs)
    return {{"median_us": round(med, 4), "rel_iqr": round((xs[(3*n)//4] - xs[n//4]) / med, 4), "max_us": round(max(xs), 4)}}
a1, a2 = stat(measure()), stat(measure())
ratio = a1["median_us"] / a2["median_us"]
print(json.dumps({{"card": {card}, "cpu": {cpu}, "a": a1, "b": a2, "aa_d": round(max(ratio, 1.0/ratio)-1.0, 4), "max_rel_iqr": max(a1["rel_iqr"], a2["rel_iqr"])}}))'''
    env = os.environ.copy()
    env.update({"PYTHONPATH": str(ROOT), "HIP_VISIBLE_DEVICES": str(card), "HLK_DEVICE_INDEX": str(card),
                "HLK_DEVICE_PCI": PCI_BY_CARD[card], "HLK_FORBID_CTYPE_FALLBACK": "1",
                "TILELANG_DISABLE_CACHE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=240, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_health_probe(cfg: Mapping[str, Any], out_dir: Path, concurrency: str = "auto") -> dict[str, Any]:
    hw = cfg["hardware_policy"]
    if importlib.util.find_spec("runner._hip_launch") is None:
        report = {"created_at": _now_iso(), "passed": False, "native_hip_launch": False, "reason": "runner._hip_launch missing", "formal_performance_eligible": False}
        _write_json(out_dir / "health_probe.json", report)
        _append_state(out_dir, "probe", "all", "blocked", report["reason"])
        return report
    if os.environ.get("HLK_FORBID_CTYPE_FALLBACK") != "1":
        raise RuntimeError("HLK_FORBID_CTYPE_FALLBACK=1 is required for v8 probe")
    cpu_map = {int(k): int(v) for k, v in hw["numa_local_cpu_map"].items()}
    cards = [int(c) for c in hw.get("preferred_probe_cards", [5, 6])]
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda card: _probe_card(card, cpu_map[card]), cards))
    except Exception as exc:
        report = {"created_at": _now_iso(), "passed": False, "native_hip_launch": True, "reason": f"probe_error: {exc}", "formal_performance_eligible": False}
        _write_json(out_dir / "health_probe.json", report)
        _append_state(out_dir, "probe", "all", "failed", str(exc))
        return report
    max_s01 = max(max(row["a"]["median_us"], row["b"]["median_us"]) for row in results)
    max_iqr = max(float(row["max_rel_iqr"]) for row in results)
    max_d = max(float(row["aa_d"]) for row in results)
    s01_ok = max_s01 <= float(hw["probe_s01_max_us"])
    clean = max_iqr <= float(hw["probe_aa_max_iqr"]) and max_d <= float(hw["probe_aa_max_d"])
    selected = 2 if concurrency == "2" or (concurrency == "auto" and clean) else 1
    report = {"created_at": _now_iso(), "passed": bool(s01_ok), "native_hip_launch": True,
              "s01_median_us": round(max_s01, 4), "max_s01_median_us": round(max_s01, 4),
              "max_rel_iqr": round(max_iqr, 4), "max_aa_d": round(max_d, 4),
              "two_card_clean": clean, "selected_concurrency": selected,
              "selected_cards": cards if selected == 2 else [5], "cards": results,
              "formal_performance_eligible": False}
    _write_json(out_dir / "health_probe.json", report)
    _append_state(out_dir, "probe", "all", "passed" if s01_ok else "failed",
                  f"s01={max_s01:.4f}us iqr={max_iqr:.4f} d={max_d:.4f}")
    return report


def _audit_pass(run_dir: Path) -> bool:
    try:
        return (run_dir / "trajectory.json").is_file() and json.loads((run_dir / "audit.json").read_text(encoding="utf-8")).get("verdict") == "PASS"
    except (OSError, json.JSONDecodeError):
        return False


def _decode_audit_json(stdout: str) -> dict[str, Any] | None:
    """Extract the audit object even when the module emits harmless prefixes.

    The audit CLI normally prints one JSON object.  A compiler/runtime warning
    on stdout must not turn a valid audit into a false ``NO_AUDIT`` receipt, so
    scan JSON object boundaries and accept the first object carrying a verdict.
    Invalid output is retained separately by ``_audit_run`` for diagnosis.
    """
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", stdout):
        try:
            value, _ = decoder.raw_decode(stdout[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "verdict" in value:
            return value
    return None


def _audit_run(run_dir: Path, env: Mapping[str, str]) -> str:
    proc = subprocess.run([sys.executable, "-m", "analysis.hip_skeleton_audit", str(run_dir)], cwd=ROOT, env=dict(env), capture_output=True, text=True, check=False)
    parsed = _decode_audit_json(proc.stdout)
    if parsed is not None:
        _write_json(run_dir / "audit.json", parsed)
    elif proc.stdout.strip():
        # Keep diagnostics without pretending that they are a machine-readable
        # audit receipt.  This prevents a stale/invalid JSON file from being
        # interpreted as a PASS or silently hiding the actual failure.
        (run_dir / "audit.stdout.log").write_text(proc.stdout, encoding="utf-8")
    if proc.stderr.strip():
        (run_dir / "audit.stderr.log").write_text(proc.stderr, encoding="utf-8")
    return str(parsed.get("verdict", "AUDIT_ERROR")) if parsed is not None else "AUDIT_ERROR"


def _campaign_root(path: Path) -> Path:
    """Return the stage output root for a nested attempt directory."""
    for marker in ("targeted", "track_a", "ablation", "track_b"):
        for parent in (path, *path.parents):
            if parent.name == marker:
                return parent.parent
    return path


def _agent_command(cfg: Mapping[str, Any], op: str, card: int, out_dir: Path, seed: int, *, skill_memory: str | None = None, skill_memory_mode: str | None = None, extended: bool = False) -> list[str]:
    model, flags = cfg["model"], cfg["campaign_flags"]
    cmd = [sys.executable, "-m", "agent.hip_skeleton_agent", "run", "--task", op, "--card", str(card),
           "--cpu-affinity", "auto", "--model-url", str(model["base_url"]), "--model-name", str(model["name"]),
           "--wire-api", str(model["wire_api"]), "--rounds", str(flags["rounds"]), "--max-repairs", str(flags["max_repairs"]),
           "--max-tokens", str(model["max_tokens"]), "--gen-max-tokens", str(model["gen_max_tokens"]),
           "--timeout-s", str(model["timeout_s"]), "--llm-retries", str(model["llm_retries"]),
           "--temperature", str(model["temperature"]), "--seed", str(seed), "--regime-mode", str(flags["regime_mode"]),
           "--holdout-spec", str(cfg["source_scope"]["holdout_spec"]), "--shape-spec", str(cfg["source_scope"]["main_shape_spec"]),
           "--allow-custom-splits", "--max-custom-splits", str(flags["max_custom_splits"]), "--enable-slot-patch",
           "--from-scratch", "--cooldown-failures", str(flags["cooldown_failures"]),
           "--gen-max-repairs", str(flags["gen_max_repairs"]), "--min-free-gib", str(cfg["hardware_policy"]["min_free_gib"]),
           "--max-busy", str(cfg["hardware_policy"]["max_busy_percent"]), "--out", str(out_dir)]
    if skill_memory:
        cmd.extend(["--skill-memory", skill_memory])
        cmd.extend(["--skill-memory-mode", skill_memory_mode or "on_stagnation"])
    if extended:
        cmd.append("--enable-extended-catalog")
    return cmd


def _run_agent(cfg: Mapping[str, Any], root: Path, op: str, card: int, seed: int, *, skill_memory: str | None = None, skill_memory_mode: str | None = None, extended: bool = False) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    for child in sorted(root.iterdir()):
        if child.is_dir() and _audit_pass(child):
            return {"operator": op, "status": "PASS", "run_dir": str(child), "skipped": True}
    env = os.environ.copy()
    env.update({"PYTHONPATH": str(ROOT), "HIP_VISIBLE_DEVICES": str(card), "HLK_DEVICE_INDEX": str(card),
                "HLK_DEVICE_PCI": PCI_BY_CARD[card], "HLK_FORBID_CTYPE_FALLBACK": "1",
                "TILELANG_DISABLE_CACHE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    result: dict[str, Any] = {"operator": op, "status": "NO_TRAJECTORY"}
    for attempt, actual_seed in enumerate((seed, seed + 1), start=1):
        run_dir = root / f"seed{actual_seed}-a{attempt}"
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "run.log").open("w", encoding="utf-8") as log:
            proc = subprocess.run(_agent_command(cfg, op, card, run_dir, actual_seed, skill_memory=skill_memory, skill_memory_mode=skill_memory_mode, extended=extended),
                                  cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        verdict = _audit_run(run_dir, env) if (run_dir / "trajectory.json").is_file() else "NO_TRAJECTORY"
        if scan_secrets(run_dir):
            raise RuntimeError(f"secret scan failed for {run_dir}")
        result = {"operator": op, "status": verdict, "returncode": proc.returncode, "run_dir": str(run_dir), "seed": actual_seed}
        _append_state(_campaign_root(root), op, "run", verdict, f"card={card} seed={actual_seed}")
        # Preserve both failure classes and retry once with seed+1. A missing
        # trajectory usually means Round-0 failed before the agent could write
        # its normal receipt, so it needs the same bounded recovery as an
        # explicit GENERATION_FAILED trajectory.
        if verdict not in {"GENERATION_FAILED", "NO_TRAJECTORY"}:
            return result
    return result


def _stage_plan(cfg: Mapping[str, Any], stage: str) -> list[dict[str, Any]]:
    if stage == "targeted":
        return [{"op": op, "seed": 2026, "skill": None, "extended": False} for op in cfg["targeted_pain_operators"]]
    if stage == "track_a":
        return [{"op": op, "seed": 2026, "skill": None, "extended": False} for op in cfg["operators"]]
    if stage == "ablation":
        memory = str(cfg["multiseed_ablation"]["skill_memory_path"])
        return [{"op": op, "seed": seed, "skill": skill, "extended": False}
                for op in cfg["multiseed_ablation"]["operators"]
                for seed in cfg["multiseed_ablation"]["seeds"] for skill in (None, memory)]
    if stage == "track_b":
        return [{"op": op, "seed": 2026, "skill": None, "extended": True} for op in cfg["track_b_matmul"]["operators"]]
    raise ValueError(stage)


def _run_track_b_item(cfg: Mapping[str, Any], out_dir: Path, item: Mapping[str, Any], card: int) -> dict[str, Any]:
    op = str(item["op"])
    agent = _run_agent(cfg, out_dir / "track_b" / "agent" / op, op, card, int(item["seed"]), extended=True)
    oracle_root = out_dir / "track_b" / "oracle_v8_ext" / op
    oracle_root.mkdir(parents=True, exist_ok=True)
    result_path = oracle_root / "deep_opt_result.json"
    if result_path.is_file():
        oracle_status = "PASS"
    else:
        env = os.environ.copy()
        env.update({"PYTHONPATH": str(ROOT), "HIP_VISIBLE_DEVICES": str(card), "HLK_DEVICE_INDEX": str(card),
                    "HLK_DEVICE_PCI": PCI_BY_CARD[card], "HLK_FORBID_CTYPE_FALLBACK": "1"})
        cmd = [sys.executable, "scripts/hip_deep_optimize.py", "--task", op, "--card", str(card),
               "--cpu-affinity", "auto", "--shape-spec", str(cfg["source_scope"]["main_shape_spec"]),
               "--out", str(oracle_root), "--enable-extended-catalog", "--confirm-five-windows", "--check-holdout"]
        with (oracle_root / "run.log").open("w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        oracle_status = "PASS" if proc.returncode == 0 and result_path.is_file() else f"FAILED_RC{proc.returncode}"
    return {"operator": op, "agent": agent, "oracle_status": oracle_status, "oracle_dir": str(oracle_root)}


def _selected_cards(out_dir: Path, cfg: Mapping[str, Any], concurrency: str) -> list[int]:
    if concurrency == "auto":
        path = out_dir / "health_probe.json"
        if not path.is_file():
            raise RuntimeError("health_probe.json is required before campaign stages")
        probe = json.loads(path.read_text(encoding="utf-8"))
        if not probe.get("native_hip_launch") or not probe.get("passed"):
            raise RuntimeError("health probe did not pass native/S01 gate")
        return [int(c) for c in probe.get("selected_cards", [5])][:int(probe.get("selected_concurrency", 1))]
    if concurrency == "1":
        return [5]
    if concurrency == "2":
        return [5, 6]
    raise ValueError(concurrency)


def run_stage(cfg: Mapping[str, Any], out_dir: Path, stage: str, concurrency: str = "auto") -> dict[str, Any]:
    validate_qwen_only(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    if stage == "probe":
        return run_health_probe(cfg, out_dir, concurrency)
    if stage == "audit":
        return write_audit_summary(cfg, out_dir)
    cards = _selected_cards(out_dir, cfg, concurrency)
    plan = _stage_plan(cfg, stage)
    _write_json(out_dir / f"{stage}_plan.json", {"stage": stage, "items": plan, "concurrency": len(cards), "formal_performance_eligible": False})
    if stage == "track_b":
        results = [_run_track_b_item(cfg, out_dir, item, cards[index % len(cards)]) for index, item in enumerate(plan)]
    elif stage == "ablation":
        skill_memory_mode = str(cfg.get("multiseed_ablation", {}).get("skill_memory_mode", "always"))
        def work(pair: tuple[int, Mapping[str, Any]]) -> dict[str, Any]:
            index, item = pair
            label = "skill_on" if item["skill"] else "skill_off"
            root = out_dir / "ablation" / str(item["op"]) / f"seed{item['seed']}" / label
            return _run_agent(cfg, root, str(item["op"]), cards[index % len(cards)], int(item["seed"]), skill_memory=str(item["skill"]) if item["skill"] else None, skill_memory_mode=skill_memory_mode)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(cards)) as pool:
            results = list(pool.map(work, list(enumerate(plan))))
    else:
        def work(pair: tuple[int, Mapping[str, Any]]) -> dict[str, Any]:
            index, item = pair
            return _run_agent(cfg, out_dir / stage / str(item["op"]), str(item["op"]), cards[index % len(cards)], int(item["seed"]), extended=bool(item["extended"]))
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(cards)) as pool:
            results = list(pool.map(work, list(enumerate(plan))))
    pass_count = sum(1 for item in results if item.get("status") == "PASS" or item.get("agent", {}).get("status") == "PASS")
    result = {"stage": stage, "items": results, "pass_count": pass_count, "total": len(plan), "formal_performance_eligible": False}
    _write_json(out_dir / f"{stage}_result.json", result)
    _append_state(out_dir, stage, "all", "complete", f"pass={pass_count}/{len(plan)}")
    return result


def _load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _find_pass_run(root: Path) -> Path | None:
    candidates = sorted((p for p in root.rglob("trajectory.json") if p.is_file()), key=lambda p: p.stat().st_mtime)
    for path in reversed(candidates):
        if _audit_pass(path.parent):
            return path.parent
    return candidates[-1].parent if candidates else None


def _metric_from_run(run: Path) -> dict[str, Any]:
    trajectory, audit = _load_json(run / "trajectory.json"), _load_json(run / "audit.json")
    summary = trajectory.get("summary") or audit.get("summary") or {}
    ledger = trajectory.get("cost_ledger") or audit.get("cost_ledger") or {}
    holdout = (trajectory.get("final_eval") or {}).get("holdout") or {}
    holdout_routes = audit.get("holdout_routes") or []
    return {
        "run_dir": str(run), "verdict": audit.get("verdict", "MISSING"),
        "geomean_opt_vs_pytorch": summary.get("geomean_opt_vs_pytorch"),
        "geomean_vs_g0": summary.get("geomean_vs_g0"),
        "pass_1_5x_opt": summary.get("pass_1_5x_opt"), "pass_1_5x_g0": summary.get("pass_1_5x_g0"),
        "core_slot_promoted": int(ledger.get("core_slot_promoted", 0) or 0),
        "core_slot_attempts": int(ledger.get("core_slot_attempts", 0) or 0),
        # Keep the legacy attempt counters for diagnostics.  The public
        # summary uses ``unstable_rounds`` below so the denominator is the
        # number of campaign rounds, rather than the number of shape attempts.
        "unstable_attempts": int(ledger.get("gate3_rejected", 0) or 0) + int(ledger.get("unstable", 0) or 0),
        "unstable": _unstable_round_count(run),
        "unstable_rounds": _unstable_round_count(run),
        "holdout_count": max(len((holdout.get("opt_metrics") or {})), len(holdout_routes)),
        "summary": summary, "cost_ledger": ledger,
    }


def _unstable_round_count(run: Path) -> int:
    """Count rounds containing an unstable shape outcome.

    A Gate-3 receipt can contain several shapes and retries.  Counting those
    receipts directly inflated v8's unstable total.  The protocol denominator
    is one per recorded round, so a round is counted at most once here.
    """
    traj = _load_json(run / "trajectory.json")
    rounds = traj.get("rounds") or []
    count = 0
    for rec in rounds:
        unstable = False
        for att in rec.get("attempts") or []:
            statuses = att.get("statuses") or {}
            if any(str(status).lower() == "unstable" for status in statuses.values()):
                unstable = True
                break
            outcome = str(att.get("outcome") or att.get("failed_stage") or "").lower()
            if "unstable" in outcome or outcome == "reject_jitter_spared":
                unstable = True
                break
        if unstable:
            count += 1
    return count


def _find_any_run(root: Path) -> Path | None:
    candidates = sorted((p for p in root.rglob("audit.json") if p.is_file()), key=lambda p: p.stat().st_mtime)
    if candidates:
        return candidates[-1].parent
    candidates = sorted((p for p in root.rglob("trajectory.json") if p.is_file()), key=lambda p: p.stat().st_mtime)
    return candidates[-1].parent if candidates else None


def _stats(values: Sequence[float], *, total_expected: int | None = None) -> dict[str, Any]:
    vals = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    n = len(vals)
    mean = statistics.mean(vals) if vals else None
    std = statistics.stdev(vals) if n > 1 else None
    # Small-sample t critical values are part of the protocol.  Do not use a
    # normal approximation for N=2 or N=3.
    critical = {2: 12.706, 3: 4.303, 4: 3.182}.get(n)
    ci = critical * std / math.sqrt(n) if critical is not None and std is not None else None
    expected = int(total_expected) if total_expected is not None else n
    result = {
        "n": n,
        "mean": round(mean, 6) if mean is not None else None,
        "std": round(std, 6) if std is not None else None,
        "ci95": round(ci, 6) if ci is not None else None,
        "t_critical": critical,
        "completion_rate": round(n / expected, 6) if expected > 0 else None,
        "observed_pass_values": [round(v, 6) for v in vals],
        "observed_pass_mean": round(mean, 6) if mean is not None else None,
        "observed_pass_std": round(std, 6) if std is not None else None,
        "ci95_half_width": round(ci, 6) if ci is not None else None,
        "total_expected": expected,
    }
    return result


def _track_b_catalog_counts(sweep: Mapping[str, Any], trajectory: Mapping[str, Any] | None = None) -> dict[str, int]:
    """Count extended-catalog attempts and *selected* k-major/split-K candidates.

    ``mm3`` Oracle rows identify K-major kernels by layout rather than by a
    precision string.  A passing screening row is only a trial.  Kept counts
    come from ``selected_after_confirm``/explicit promotion receipts, and the
    Agent trajectory is included as a separate source of the same accounting.
    """
    counts = {
        "kmaj_tried": 0, "kmaj_kept": 0, "split_k_tried": 0, "split_k_kept": 0,
        "agent_kmaj_tried": 0, "agent_kmaj_kept": 0,
        "agent_split_k_tried": 0, "agent_split_k_kept": 0,
    }
    def is_kmaj(knobs: Mapping[str, Any]) -> bool:
        return str(knobs.get("precision") or "").startswith("kmaj_") or str(knobs.get("layout") or "") == "kmaj_half_lds"
    def is_split(knobs: Mapping[str, Any]) -> bool:
        try:
            return int(knobs.get("split_k") or 1) > 1
        except (TypeError, ValueError):
            return False
    if not isinstance(sweep, Mapping):
        return counts
    for entry in sweep.values():
        if not isinstance(entry, Mapping):
            continue
        results = entry.get("all_results") or []
        for row in results:
            knobs = row.get("knobs") or {}
            precision = str(knobs.get("precision") or "")
            split_k = int(knobs.get("split_k") or 1)
            if is_kmaj(knobs):
                counts["kmaj_tried"] += 1
            if is_split(knobs):
                counts["split_k_tried"] += 1
        selected = entry.get("selected_after_confirm") or {}
        if isinstance(selected, Mapping):
            knobs = selected.get("knobs") or {}
            if is_kmaj(knobs):
                counts["kmaj_kept"] += 1
            if is_split(knobs):
                counts["split_k_kept"] += 1
    for rec in (trajectory or {}).get("rounds") or []:
        for att in rec.get("attempts") or []:
            knobs = att.get("knobs") or {}
            if not isinstance(knobs, Mapping):
                continue
            kept = bool(att.get("kept")) or str(att.get("outcome") or "").lower() == "promoted"
            if is_kmaj(knobs):
                counts["agent_kmaj_tried"] += 1
                if kept:
                    counts["agent_kmaj_kept"] += 1
            if is_split(knobs):
                counts["agent_split_k_tried"] += 1
                if kept:
                    counts["agent_split_k_kept"] += 1
    counts["kmaj_tried"] += counts["agent_kmaj_tried"]
    counts["kmaj_kept"] += counts["agent_kmaj_kept"]
    counts["split_k_tried"] += counts["agent_split_k_tried"]
    counts["split_k_kept"] += counts["agent_split_k_kept"]
    return counts


def write_audit_summary(cfg: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    validate_qwen_only(cfg)
    track_a: dict[str, Any] = {}
    for op in cfg["operators"]:
        run = _find_pass_run(out_dir / "track_a" / op)
        track_a[op] = _metric_from_run(run) if run else {"verdict": "MISSING"}
    ratios = [float(item["geomean_opt_vs_pytorch"]) for item in track_a.values() if item.get("geomean_opt_vs_pytorch")]
    geometric_mean = math.exp(sum(math.log(value) for value in ratios) / len(ratios)) if len(ratios) == len(cfg["operators"]) else None
    core_attempts = sum(int(item.get("core_slot_attempts") or 0) for item in track_a.values())
    core_promoted = sum(int(item.get("core_slot_promoted") or 0) for item in track_a.values())
    track_a_summary = {
        "operators": track_a, "audit_pass_count": sum(item.get("verdict") == "PASS" for item in track_a.values()),
        "geomean_opt_vs_pytorch": round(geometric_mean, 6) if geometric_mean else None,
        "pass_1_5x_opt_total": sum(int(item.get("pass_1_5x_opt") or 0) for item in track_a.values()),
        "core_slot_hit_rate": round(core_promoted / core_attempts, 6) if core_attempts else None,
        "core_slot_promoted": core_promoted, "core_slot_attempts": core_attempts,
        "unstable_count": sum(int(item.get("unstable") or 0) for item in track_a.values()),
        "holdout_count": sum(int(item.get("holdout_count") or 0) for item in track_a.values()),
    }
    ablation: dict[str, Any] = {}
    for op in cfg["multiseed_ablation"]["operators"]:
        ablation[op] = {}
        for arm in ("skill_off", "skill_on"):
            metrics = []
            expected = len(cfg["multiseed_ablation"].get("seeds", ()))
            observed_runs = []
            for path in sorted((out_dir / "ablation" / op).glob(f"seed*/{arm}")):
                run = _find_any_run(path)
                if run and _audit_pass(run):
                    metrics.append(_metric_from_run(run))
                    observed_runs.append({"run_dir": str(run), "verdict": "PASS"})
                elif run:
                    audit = _load_json(run / "audit.json")
                    observed_runs.append({"run_dir": str(run), "verdict": audit.get("verdict", "FAILED")})
            ablation[op][arm] = {
                "runs": metrics,
                "observed_runs": observed_runs,
                "completion_rate": round(len(metrics) / expected, 6) if expected else None,
                "geomean_vs_g0": _stats([m["geomean_vs_g0"] for m in metrics], total_expected=expected),
                "geomean_opt_vs_pytorch": _stats([m["geomean_opt_vs_pytorch"] for m in metrics], total_expected=expected),
                "pass_1_5x_opt": _stats([m["pass_1_5x_opt"] for m in metrics], total_expected=expected),
            }
    track_b = {}
    for op in cfg["track_b_matmul"]["operators"]:
        agent_run = _find_pass_run(out_dir / "track_b" / "agent" / op)
        oracle = _load_json(out_dir / "track_b" / "oracle_v8_ext" / op / "deep_opt_result.json")
        sweep = _load_json(out_dir / "track_b" / "oracle_v8_ext" / op / "sweep_summary.json")
        agent_trajectory = _load_json(agent_run / "trajectory.json") if agent_run else {}
        catalog_counts = _track_b_catalog_counts(sweep, agent_trajectory)
        oracle_summary = oracle.get("summary") or {}
        track_b[op] = {
            "agent": _metric_from_run(agent_run) if agent_run else {"verdict": "MISSING"},
            "oracle_v8_ext": oracle_summary,
            # Keep both denominators explicit.  opt_vs_g0 is diagnostic only.
            "vs_pytorch": oracle_summary.get("geomean_opt_vs_pytorch"),
            "opt_vs_g0": oracle_summary.get("geomean_vs_g0"),
            **catalog_counts,
            "sweep_summary": sweep,
            "oracle_result_present": bool(oracle),
        }
    leaks = scan_secrets(out_dir)
    summary = {"schema_version": "hip-v8-qwen-freeze-summary-v1", "created_at": _now_iso(),
               "model": cfg["model"]["name"], "formal_performance_eligible": False,
               "secret_scan_hits": len(leaks), "track_a": track_a_summary, "ablation": ablation, "track_b": track_b}
    _write_json(out_dir / "summary.json", summary)
    lines = ["# HIP-Forge v8 Qwen Freeze Audit", "",
             "- Model: Qwen3.8-Flash-Next at http://127.0.0.1:8003/v1",
             "- formal_performance_eligible: false",
             f"- Track A audit: {track_a_summary['audit_pass_count']}/{len(cfg['operators'])}",
             f"- Track A geometric mean vs PyTorch: {track_a_summary['geomean_opt_vs_pytorch']}",
             f"- Track A pass count: {track_a_summary['pass_1_5x_opt_total']}/100",
             f"- core @SLOT hit rate: {track_a_summary['core_slot_hit_rate']}",
             f"- Holdout records: {track_a_summary['holdout_count']}",
             f"- Secret scan hits: {len(leaks)}", "", "## Track A", "",
             "| Operator | Audit | Geomean vs PT | Pass >=1.5x | Core @SLOT | Unstable | Holdout |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for op in cfg["operators"]:
        item = track_a[op]
        lines.append(f"| {op} | {item.get('verdict', 'MISSING')} | {item.get('geomean_opt_vs_pytorch', '—')} | {item.get('pass_1_5x_opt', '—')} | {item.get('core_slot_promoted', 0)}/{item.get('core_slot_attempts', 0)} | {item.get('unstable', 0)} | {item.get('holdout_count', 0)} |")
    lines += ["", "## Ablation", "", "N=3 statistics use mean, standard deviation, and 95% CI half-width. t(0.975, df=2)=4.303.", ""]
    for op, arms in ablation.items():
        for arm, data in arms.items():
            stat = data["geomean_vs_g0"]
            lines.append(f"- {op} {arm}: mean={stat['mean']}, std={stat['std']}, 95% CI ±{stat['ci95']}")
    lines += ["", "## Track B", "", "Track B uses extended_catalog and independent Oracle-v8-ext receipts. It is excluded from Track A totals.", ""]
    for op, data in track_b.items():
        lines.append(f"- {op}: agent={data['agent'].get('verdict', 'MISSING')}, oracle_present={data['oracle_result_present']}")
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    leaks = scan_secrets(out_dir)
    summary["secret_scan_hits"] = len(leaks)
    _write_json(out_dir / "summary.json", summary)
    rows = [f"{_sha256_file(path)}  {path.relative_to(out_dir).as_posix()}"
            for path in sorted(out_dir.rglob("*")) if path.is_file() and path.name != "manifest.sha256"]
    (out_dir / "manifest.sha256").write_text("\n".join(rows) + "\n", encoding="utf-8")
    _append_state(out_dir, "audit", "all", "complete", f"secret_hits={len(leaks)}")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out", required=True)
    parser.add_argument("--stage", required=True, choices=("probe", "targeted", "track_a", "ablation", "track_b", "audit"))
    parser.add_argument("--wait-for-idle", action="store_true")
    parser.add_argument("--concurrency", choices=("auto", "1", "2"), default="auto")
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args(argv)
    config_path = _resolve_path(args.config)
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    validate_qwen_only(cfg)
    out_dir = Path(args.out).resolve()
    build_protocol_record(config_path, out_dir)
    if args.wait_for_idle:
        wait_for_idle(out_dir, cfg, args.poll_seconds)
    result = run_stage(cfg, out_dir, args.stage, args.concurrency)
    if args.stage == "probe" and not result.get("passed"):
        return 1
    if args.stage == "audit" and result.get("secret_scan_hits", 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
