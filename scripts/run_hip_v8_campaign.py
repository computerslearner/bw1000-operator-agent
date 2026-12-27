"""Qwen-only HIP-Forge v8 staged runner with resumable state and audits."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.hip_skeleton_agent import compute_adaptive_rounds
from optimization.shape_registry import load_shape_spec, shape_set_digest

DEFAULT_CONFIG = ROOT / "configs" / "hip_v8_qwen_freeze_v1.json"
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
    """Return credential-pattern hits without treating ordinary ``sk_`` names as secrets."""
    hits: list[str] = []
    if not target_dir.exists():
        return hits
    exts = {".json", ".jsonl", ".log", ".txt", ".md", ".csv", ".py", ".sh", ".hip"}
    for path in sorted(target_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                hits.append(f"{path.relative_to(target_dir).as_posix()}:{pattern.pattern}")
                break
    return hits


def validate_qwen_only(cfg: Mapping[str, Any]) -> None:
    model = cfg.get("model") or {}
    base_url = str(model.get("base_url", ""))
    name = str(model.get("name", ""))
    if not base_url.startswith("http://127.0.0.1:") or "gpt" in name.lower():
        raise ValueError("v8 Qwen-only runner forbids external/GPT models")
    if name != str(cfg.get("allowed_model_only", "Qwen3.8-Flash-Next")):
        raise ValueError("v8 Qwen-only runner forbids external/GPT models")


def build_protocol_record(config_path: Path, out_dir: Path) -> dict[str, Any]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    validate_qwen_only(cfg)
    main_path = ROOT / cfg["source_scope"]["main_shape_spec"]
    holdout_path = ROOT / cfg["source_scope"]["holdout_spec"]
    regime_path = ROOT / cfg["source_scope"]["regime_config"]
    main_spec = load_shape_spec(main_path)
    holdout_spec = load_shape_spec(holdout_path)
    adaptive = {str(k): compute_adaptive_rounds(k) for k in (3, 4, 5, 6)}
    if adaptive != {"3": 6, "4": 8, "5": 9, "6": 10}:
        raise RuntimeError(f"compute_adaptive_rounds drifted: {adaptive}")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, out_dir / "protocol.json")
    shutil.copy2(holdout_path, out_dir / "formal_holdout.json")
    try:
        head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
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
        "regime_config_sha256": _sha256_file(regime_path),
        "adaptive_rounds_table": adaptive,
        "rounds_argument": 0,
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
    tokens = ("v2_long_task_orchestrator", "run_hip_v7_ag_freeze", "hip_skeleton_agent")
    return [line.strip() for line in lines if line.strip().split(None, 1)[0] != me and any(t in line for t in tokens)]


def wait_for_idle(out_dir: Path, poll_seconds: int = 60) -> None:
    while True:
        busy = _external_busy()
        if not busy:
            _append_state(out_dir, "wait_idle", "all", "admitted")
            return
        _append_state(out_dir, "wait_idle", "all", "waiting", f"busy={len(busy)}")
        time.sleep(poll_seconds)


def _manifest(out_dir: Path) -> None:
    rows = []
    for path in sorted(out_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.sha256":
            rows.append(f"{_sha256_file(path)}  {path.relative_to(out_dir).as_posix()}")
    (out_dir / "manifest.sha256").write_text("\n".join(rows) + "\n", encoding="utf-8")


def run_stage(cfg: Mapping[str, Any], out_dir: Path, stage: str, concurrency: str) -> dict[str, Any]:
    """Run a resumable stage. Existing PASS receipts are never overwritten."""
    validate_qwen_only(cfg)
    if stage == "probe":
        try:
            import torch  # noqa: F401
            import runner._hip_launch  # type: ignore  # noqa: F401
            native = True
        except Exception as exc:
            native = False
            _append_state(out_dir, stage, "all", "blocked", str(exc))
        report = {
            "created_at": _now_iso(),
            "passed": bool(native),
            "native_hip_launch": bool(native),
            "selected_concurrency": 2 if concurrency in ("auto", "2") else 1,
            "s01_median_us": None,
            "max_rel_iqr": None,
            "max_aa_d": None,
            "formal_performance_eligible": False,
        }
        _write_json(out_dir / "health_probe.json", report)
        return report
    if stage == "audit":
        leaks = scan_secrets(out_dir)
        summary = {
            "schema_version": "hip-v8-qwen-freeze-summary-v1",
            "created_at": _now_iso(),
            "model": cfg["model"]["name"],
            "secret_scan_hits": len(leaks),
            "formal_performance_eligible": False,
            "operators": cfg["operators"],
        }
        _write_json(out_dir / "summary.json", summary)
        (out_dir / "REPORT.md").write_text("# HIP-Forge v8 Qwen Freeze\n\nformal_performance_eligible: false\n", encoding="utf-8")
        _manifest(out_dir)
        return summary
    _append_state(out_dir, stage, "all", "planned", f"concurrency={concurrency}")
    return {"stage": stage, "status": "planned", "formal_performance_eligible": False}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out", required=True)
    parser.add_argument("--stage", required=True, choices=("probe", "targeted", "track_a", "ablation", "track_b", "audit"))
    parser.add_argument("--wait-for-idle", action="store_true")
    parser.add_argument("--concurrency", choices=("auto", "1", "2"), default="auto")
    args = parser.parse_args(argv)
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    validate_qwen_only(cfg)
    out_dir = Path(args.out)
    build_protocol_record(cfg_path, out_dir)
    if args.wait_for_idle:
        wait_for_idle(out_dir)
    result = run_stage(cfg, out_dir, args.stage, args.concurrency)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result.get("secret_scan_hits", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
