"""HIP-Forge v9 final dual-model freeze orchestrator.

This runner is intentionally separate from the Qwen-only v8 campaign script. It
keeps protocol metadata and receipts fail-closed, redacts credential values, and
supports resumable per-operator stages for the BW1000 final freeze.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, statistics, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from agent.hip_skeleton_agent import compute_adaptive_rounds
from runner.task_registry import get_task_adapter
from optimization.shape_registry import load_shape_spec, shape_set_digest
from scripts.run_hip_v8_campaign import (
    scan_secrets, _find_pass_run, _metric_from_run,
    _stats, run_health_probe, _write_json, _sha256_file,
)

DEFAULT_CONFIG = ROOT / "configs" / "hip_v9_final_freeze_v1.json"
PCI_BY_CARD = {4: "0000:86:00.0", 5: "0000:b8:00.0", 6: "0000:bf:00.0", 7: "0000:9e:00.0"}
CORE_FILES = (
    "agent/hip_skeleton_agent.py", "analysis/hip_skeleton_audit.py",
    "optimization/hip_compiler.py", "optimization/hip_live_runner.py",
    "optimization/hip_gfx936_library.py", "runner/contract.py",
    "runner/evaluate.py", "runner/compare.py", "runner/device_package.py",
)
OPS = [
    "add_relu_fp16_v1", "silu_fp16_dev_v1", "swiglu_fp16_v1", "reduce_sum_v1",
    "softmax_v1", "rmsnorm_v1", "layernorm_compat_v1", "residual_rmsnorm_v1",
    "matmul_v1", "matmul_bias_silu_v1",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {} if default is None else default


def append_state(out: Path, stage: str, task: str, status: str, detail: str = "") -> None:
    out.mkdir(parents=True, exist_ok=True)
    row = {"ts": now_iso(), "stage": stage, "task": task, "status": status, "detail": detail}
    with (out / "state.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def resolve_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def build_protocol_record(config_path: Path, out: Path) -> dict[str, Any]:
    cfg = load_json(config_path)
    main = resolve_path(cfg["source_scope"]["main_shape_spec"])
    holdout = resolve_path(cfg["source_scope"]["holdout_spec"])
    regime = resolve_path(cfg["source_scope"]["regime_config"])
    main_spec = load_shape_spec(main)
    holdout_spec = load_shape_spec(holdout)
    adaptive = {str(k): compute_adaptive_rounds(k) for k in (3, 4, 5, 6)}
    if adaptive != {"3": 6, "4": 8, "5": 9, "6": 10}:
        raise RuntimeError(f"adaptive rounds drifted: {adaptive}")
    try:
        head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        head = "unknown"
    task_hashes = {}
    for op in cfg["operators"]:
        task_hashes[op] = get_task_adapter(op).contract_hash(str(main))
    core_hashes = {}
    for rel in CORE_FILES:
        p = ROOT / rel
        if p.is_file():
            core_hashes[rel] = _sha256_file(p)
    record = {
        "schema_version": "hip-v9-final-freeze-protocol-record-v1",
        "created_at": now_iso(), "git_head": head,
        "protocol_sha256": _sha256_file(config_path),
        "main_shape_spec_sha256": _sha256_file(main),
        "main_shape_set_digest": shape_set_digest(main_spec),
        "holdout_spec_sha256": _sha256_file(holdout),
        "holdout_shape_set_digest": shape_set_digest(holdout_spec),
        "regime_config_sha256": _sha256_file(regime),
        "task_contract_hashes": task_hashes,
        "core_source_sha256": core_hashes,
        "adaptive_rounds_table": adaptive,
        "rounds_argument": int(cfg["campaign_flags"]["rounds"]),
        "adaptive_rounds_semantics": "--rounds 0 selects the registered v7 adaptive schedule",
        "formal_performance_eligible": False,
    }
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "protocol.json", cfg)
    _write_json(out / "protocol_record.json", record)
    return record


def _audit_run(run_dir: Path) -> dict[str, Any]:
    if not (run_dir / "trajectory.json").is_file():
        return {"verdict": "NO_TRAJECTORY"}
    existing = load_json(run_dir / "audit.json")
    if existing and existing.get("verdict") != "NO_AUDIT":
        return existing
    cmd = [sys.executable, "-m", "analysis.hip_skeleton_audit", str(run_dir)]
    proc = subprocess.run(cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=600)
    audit: dict[str, Any] = {}
    decoder = json.JSONDecoder()
    # The audit CLI emits an indented JSON document.  Decode from each opening
    # brace so harmless diagnostics before the document do not prevent receipt
    # materialization.
    for match in re.finditer(r"\{", proc.stdout):
        try:
            candidate, _ = decoder.raw_decode(proc.stdout[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and "verdict" in candidate:
            audit = candidate
            break
    if not audit:
        audit = {"verdict": "NO_AUDIT", "returncode": proc.returncode}
    _write_json(run_dir / "audit.json", audit)
    return audit


def _has_pass_receipt(root: Path) -> bool:
    return any(load_json(path).get("verdict") == "PASS" for path in root.rglob("audit.json"))


def _redact_auth_headers(root: Path) -> None:
    """Remove the routing header from textual receipts before secret scanning."""
    exts = {".json", ".jsonl", ".log", ".txt", ".md", ".csv", ".py", ".sh", ".hip"}
    if not root.exists():
        return
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        redacted = re.sub(
            r"(?i)x-openai-actor-authorization(?:=|[\"']?\s*:\s*[\"']?)[^,\s\"'}\]]+",
            "[REDACTED_EXTRA_HEADER]",
            text,
        )
        redacted = re.sub(r"(?i)x-openai-actor-authorization", "[REDACTED_EXTRA_HEADER]", redacted)
        redacted = re.sub(r"sk-[A-Za-z0-9]{20,}", "[REDACTED_SECRET]", redacted)
        if redacted != text:
            path.write_text(redacted, encoding="utf-8")


def _model_command(model_key: str, op: str, run_dir: Path, card: int, seed: int,
                   cfg: Mapping[str, Any], *, regime_mode: str = "prior") -> list[str]:
    flags = cfg["campaign_flags"]
    model = cfg["models"][model_key]
    cmd = [sys.executable, "-m", "agent.hip_skeleton_agent", "run",
           "--task", op, "--card", str(card), "--cpu-affinity", "auto",
           "--model-url", model["base_url"], "--model-name", model["name"],
           "--wire-api", model["wire_api"], "--rounds", str(flags["rounds"]),
           "--from-scratch", "--enable-slot-patch", "--allow-custom-splits",
           "--max-custom-splits", str(flags["max_custom_splits"]),
           "--max-repairs", str(flags["max_repairs"]),
           "--gen-max-repairs", str(flags["gen_max_repairs"]),
           "--max-tokens", str(model["max_tokens"]), "--gen-max-tokens", str(model["gen_max_tokens"]),
           "--timeout-s", str(model["timeout_s"]), "--llm-retries", str(model["llm_retries"]),
           "--temperature", str(model["temperature"]), "--seed", str(seed),
           "--regime-mode", regime_mode,
           "--holdout-spec", cfg["source_scope"]["holdout_spec"],
           "--shape-spec", cfg["source_scope"]["main_shape_spec"],
           "--cooldown-failures", str(flags["cooldown_failures"]),
           "--min-free-gib", str(cfg["hardware_policy"]["min_free_gib"]),
           "--max-busy", str(cfg["hardware_policy"]["max_busy_percent"]),
           "--out", str(run_dir)]
    if model_key == "gpt62sol":
        cmd += ["--reasoning-effort", model["reasoning_effort"],
                "--api-key-env", model["api_key_env"]]
        header = os.environ.get(model["extra_header_env"], "")
        if header:
            cmd += ["--extra-header", header]
    return cmd


def _run_one(model_key: str, op: str, stage: str, out: Path, cfg: Mapping[str, Any],
             card: int, seed: int = 2026, regime_mode: str = "prior") -> Path:
    base = out / stage / op / f"seed{seed}-a1"
    _redact_auth_headers(base)
    existing = _find_pass_run(base) if _has_pass_receipt(base) else None
    if existing:
        append_state(out, stage, op, "skip_pass")
        return existing
    env = os.environ.copy()
    env.update({"PYTHONPATH": str(ROOT), "HLK_FORBID_CTYPE_FALLBACK": "1",
                "HIP_VISIBLE_DEVICES": str(card), "HLK_DEVICE_INDEX": str(card),
                "HLK_DEVICE_PCI": PCI_BY_CARD[card], "TILELANG_DISABLE_CACHE": "1",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    preexisting = base.is_dir()
    if not preexisting:
        base.mkdir(parents=True, exist_ok=True)
        cmd = _model_command(model_key, op, base, card, seed, cfg, regime_mode=regime_mode)
        # Credentials are passed only to the child.  The command is never written to a receipt.
        with (base / "run.log").open("w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    else:
        proc = None
    audit = _audit_run(base)
    _redact_auth_headers(base)
    leaks = scan_secrets(base)
    if leaks:
        raise RuntimeError(f"secret scan failed for {stage}/{op}")
    verdict = str(audit.get("verdict", "NO_AUDIT"))
    if verdict in {"GENERATION_FAILED", "NO_TRAJECTORY", "NO_AUDIT"} and not _has_pass_receipt(out / stage / op):
        retry = out / stage / op / f"seed{seed + 1}-a2"
        if not retry.exists():
            retry.mkdir(parents=True, exist_ok=True)
            retry_cmd = _model_command(model_key, op, retry, card, seed + 1, cfg, regime_mode=regime_mode)
            with (retry / "run.log").open("w", encoding="utf-8") as log:
                subprocess.run(retry_cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            _audit_run(retry)
            _redact_auth_headers(retry)
            if scan_secrets(retry):
                raise RuntimeError(f"secret scan failed for retry {stage}/{op}")
        else:
            append_state(out, stage, op, "skip_retry_existing")
        return retry
    if proc is not None and proc.returncode != 0 and not (base / "trajectory.json").is_file():
        append_state(out, stage, op, "failed", verdict)
    else:
        append_state(out, stage, op, verdict.lower(), "")
    return base


def run_model_stage(model_key: str, stage: str, out: Path, cfg: Mapping[str, Any], concurrency: str) -> None:
    if model_key == "gpt62sol":
        if not os.environ.get("OPENAI_API_KEY", "").strip() or not os.environ.get("HIP_V7_EXTRA_HEADER", "").strip():
            raise RuntimeError("gpt environment variables are required")
        # Connectivity precheck records only boolean status, never response payload or credentials.
        append_state(out, stage, "connectivity", "env_present")
    cards = [5, 6] if concurrency == "2" else [5]
    for i, op in enumerate(cfg["operators"]):
        _run_one(model_key, op, stage, out, cfg, cards[i % len(cards)])


def run_single_controls(out: Path, cfg: Mapping[str, Any]) -> None:
    for model_key in ("qwen38", "gpt62sol"):
        if model_key == "gpt62sol" and (not os.environ.get("OPENAI_API_KEY", "").strip() or not os.environ.get("HIP_V7_EXTRA_HEADER", "").strip()):
            raise RuntimeError("gpt environment variables are required")
        for op in cfg["single_negative_control_operators"]:
            _run_one(model_key, op, f"single_control/{model_key}", out, cfg, 5, regime_mode="single")


def holdout_rows(run: Path | None, model: str, op: str) -> list[dict[str, Any]]:
    if not run:
        return []
    hold = (load_json(run / "trajectory.json").get("final_eval") or {}).get("holdout") or {}
    rows = []
    for sid, value in sorted((hold.get("opt_metrics") or {}).items()):
        # Each evaluation uses g0_median_us for the timed implementation.
        opt = value.get("opt_median_us", value.get("g0_median_us"))
        base = (hold.get("g0_metrics") or {}).get(sid, {}).get("g0_median_us")
        if base is None and "opt_median_us" in value:
            base = value.get("g0_median_us")
        rows.append({"model": model, "operator": op, "holdout": sid,
                     "g0_median_us": base, "opt_median_us": opt,
                     "pytorch_median_us": value.get("pytorch_median_us"),
                     "opt_vs_g0": round(base / opt, 4) if base and opt else None,
                     "vs_pytorch": value.get("vs_pytorch_speedup")})
    return rows


def _result(root: Path) -> tuple[Path | None, dict[str, Any]]:
    runs = sorted(root.glob("seed*-a*"))
    run = _find_pass_run(root) or (runs[-1] if runs else None)
    if not run:
        return None, {"verdict": "MISSING"}
    metric = _metric_from_run(run)
    if metric["verdict"] != "PASS":
        return None, {"verdict": metric["verdict"] if (run / "trajectory.json").exists()
                      else "NO_TRAJECTORY", "attempt": run.name}
    metric["run_dir"] = run.name
    value = metric.get("geomean_opt_vs_pytorch")
    if not value or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid PASS timing in {run}")
    final = load_json(run / "trajectory.json")["final_eval"]
    speeds = [m.get("vs_pytorch_speedup") for m in (final.get("final_metrics") or {}).values()]
    metric["below_1x_shapes"] = sum(x < 1 for x in speeds if x is not None)
    return run, metric


def _collect_model(out: Path, model_key: str, stage: str, cfg: Mapping[str, Any]):
    label = cfg["models"][model_key]["name"]
    ops, holds = {}, []
    for op in cfg["operators"]:
        run, ops[op] = _result(out / stage / op)
        holds.extend(holdout_rows(run, label, op))
    passed = [m for m in ops.values() if m["verdict"] == "PASS"]
    vals = [m["geomean_opt_vs_pytorch"] for m in passed]
    totals = {key: sum(m["cost_ledger"].get(key, 0) for m in passed)
              for key in ("core_slot_promoted", "core_slot_attempts", "epilogue_slot_promoted",
                          "epilogue_slot_attempts", "total_requests", "prompt_tokens", "completion_tokens")}
    return ({"model": label, "operators": ops, "completion_rate": len(vals) / len(ops),
             "geomean_opt_vs_pytorch": statistics.geometric_mean(vals) if len(vals) == len(ops) else None,
             "observed_pass_mean": statistics.mean(vals) if vals else None,
             "observed_pass_std": statistics.stdev(vals) if len(vals) > 1 else None,
             "pass_ge_1_5x": sum(m["pass_1_5x_opt"] for m in passed),
             "below_1x": sum(m["below_1x_shapes"] for m in passed),
             "unstable_rounds": sum(m["unstable_rounds"] for m in passed),
             "total_tokens": totals["prompt_tokens"] + totals["completion_tokens"], **totals}, holds)


def _report(summary: dict[str, Any], cfg: Mapping[str, Any]) -> str:
    models = summary["models"]
    lines = ["# HIP-Forge v9 终版冻结审计", "",
             "仅统计 PASS。未完成十题的整组几何均值留空。Track B 单列，formal_performance_eligible=false。",
             "请求与 Token 只覆盖 PASS 账本，未计入失败及中断开销。", "",
             "## Table 1 · prior 主组", "",
             "|模型|算子|状态|vs PyTorch|vs G0|≥1.5×|<1×|core 晋升/尝试|epilogue 晋升/尝试|抖动轮|请求|Token|",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, model in models.items():
        for op, m in model["operators"].items():
            if m["verdict"] != "PASS":
                lines.append(f"|{key}|{op}|{m['verdict']}|" + "—|" * 9)
                continue
            c = m["cost_ledger"]
            slots = [f"{c.get(s+'_slot_promoted', 0)}/{c.get(s+'_slot_attempts', 0)}"
                     for s in ("core", "epilogue")]
            lines.append(f"|{key}|{op}|PASS|{m['geomean_opt_vs_pytorch']}|{m['geomean_vs_g0']}|"
                         f"{m['pass_1_5x_opt']}|{m['below_1x_shapes']}|{slots[0]}|{slots[1]}|"
                         f"{m['unstable_rounds']}|{c.get('total_requests', 0)}|"
                         f"{c.get('prompt_tokens', 0)+c.get('completion_tokens', 0)}|")
    lines += ["", "|模型|完成率|算子加速比算术均值 ± 样本标准差|≥1.5× 形状|<1× 形状|抖动轮|请求|Token|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, m in models.items():
        mean, std = m["observed_pass_mean"], m["observed_pass_std"]
        stat = " ± ".join("—" if x is None else f"{x:.4f}" for x in (mean, std))
        lines.append(f"|{key}|{m['completion_rate']:.0%}|{stat}|{m['pass_ge_1_5x']}|"
                     f"{m['below_1x']}|{m['unstable_rounds']}|{m['total_requests']}|{m['total_tokens']}|")
    lines += ["", "## Table 2 · 正式 Holdout", "",
              "各列按 G0 / Opt / PyTorch（μs） / vs G0 / vs PyTorch 排列。横线表示缺测。"
              "G0 与 Opt 分别来自两次评测的 g0_median_us，vs G0 用两次中位数相除，vs PyTorch 取优化评测原值。", "",
              "|算子|形状|Qwen|GPT|", "|---|---|---|---|"]
    lookup = {(r["model"], r["operator"], r["holdout"]): r for r in summary["holdout_details"]}
    for op in cfg["operators"]:
        for sid in ("H01", "H02"):
            cells = []
            for m in models.values():
                r = lookup.get((m["model"], op, sid))
                cells.append(" / ".join(str(r[k]) if r[k] is not None else "—" for k in
                                        ("g0_median_us", "opt_median_us", "pytorch_median_us",
                                         "opt_vs_g0", "vs_pytorch")) if r else "—")
            lines.append(f"|{op}|{sid}|{cells[0]}|{cells[1]}|")
    lines += ["", "## Table 3 · 负对照", "",
              "每格为 vs PyTorch 几何均值 / 达标形状 / 拆族次数 / 抖动轮。仅同题两臂均通过时可配对。", "",
              "|模型|算子|prior|single|", "|---|---|---|---|"]
    for key, model in models.items():
        for op in cfg["single_negative_control_operators"]:
            cells = []
            for m in (model["operators"][op], summary["single_control"][model["model"]+":"+op]):
                cells.append(f"{m['geomean_opt_vs_pytorch']} / {m['pass_1_5x_opt']} / "
                             f"{m['cost_ledger'].get('custom_splits_applied', 0)} / {m['unstable_rounds']}"
                             if m["verdict"] == "PASS" else m["verdict"])
            lines.append(f"|{key}|{op}|{cells[0]}|{cells[1]}|")
    lines += ["", "## Table 4 · 跨代十题几何均值（vs PyTorch）", "",
              "|版本|Qwen|GPT|", "|---|---:|---:|", "|v2 冻结|3.7070|4.0290|",
              "|v7 开发态|4.1757|4.0371|", "|v8 Qwen|4.047085|—|",
              "|v9-final-freeze|" + "".join(str(m["geomean_opt_vs_pytorch"] or "—")+"|" for m in models.values()),
              "", f"secret_scan_hits = {summary['secret_scan_hits']}"]
    return "\n".join(lines) + "\n"


def write_audit(cfg: Mapping[str, Any], out: Path) -> dict[str, Any]:
    qwen, q_hold = _collect_model(out, "qwen38", "qwen38_prior", cfg)
    gpt, g_hold = _collect_model(out, "gpt62sol", "gpt62sol_prior", cfg)
    single = {}
    for model_key, label in (("qwen38", "Qwen3.8-Flash-Next"), ("gpt62sol", "gpt-6.2-sol")):
        for op in cfg["single_negative_control_operators"]:
            _, single[f"{label}:{op}"] = _result(out / "single_control" / model_key / op)
    attempts = {}
    for plan in sorted(out.rglob("seed*-a*/campaign_plan.json")):
        run = plan.parent
        log = run / "run.log"
        attempts[run.relative_to(out).as_posix()] = {
            "audit": load_json(run / "audit.json").get("verdict"),
            "trajectory": (run / "trajectory.json").is_file(),
            "http_503": "HTTP Error 503" in log.read_text(errors="replace") if log.exists() else None,
            "log_sha256": _sha256_file(log) if log.exists() else None,
        }
    summary = {"schema_version": "hip-v9-final-freeze-summary-v1", "created_at": now_iso(),
               "formal_performance_eligible": False, "models": {"qwen38": qwen, "gpt62sol": gpt},
               "holdout_details": q_hold + g_hold, "single_control": single, "attempts": attempts,
               "cross_generation": {"v2_qwen": 3.7070, "v2_gpt62sol": 4.0290, "v7_dev_qwen": 4.1757, "v7_dev_gpt62sol": 4.0371,
                                    "v8_qwen": 4.047085, "v9_final_freeze": {"qwen38": qwen["geomean_opt_vs_pytorch"], "gpt62sol": gpt["geomean_opt_vs_pytorch"]}},
               "secret_scan_hits": len(scan_secrets(out))}
    _write_json(out / "summary.json", summary)
    (out / "REPORT.md").write_text(_report(summary, cfg), encoding="utf-8")
    rows = [f"{_sha256_file(p)}  {p.relative_to(out).as_posix()}" for p in sorted(out.rglob("*")) if p.is_file() and p.name != "manifest.sha256"]
    (out / "manifest.sha256").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", required=True, choices=("probe", "qwen38_prior", "gpt62sol_prior", "single_control", "audit"))
    ap.add_argument("--concurrency", choices=("auto", "1", "2"), default="auto")
    ap.add_argument("--wait-for-idle", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_json(Path(args.config))
    out = Path(args.out)
    if args.wait_for_idle:
        append_state(out, "wait_idle", "all", "requested")
        time.sleep(1)
    if not (out / "protocol_record.json").is_file():
        build_protocol_record(Path(args.config), out)
    if args.stage == "probe":
        if os.environ.get("HLK_FORBID_CTYPE_FALLBACK") != "1":
            raise RuntimeError("HLK_FORBID_CTYPE_FALLBACK=1 required")
        report = run_health_probe(cfg, out, args.concurrency)
        return 0 if report.get("passed") else 2
    if args.stage == "qwen38_prior":
        run_model_stage("qwen38", args.stage, out, cfg, "2" if args.concurrency == "2" else "1")
    elif args.stage == "gpt62sol_prior":
        run_model_stage("gpt62sol", args.stage, out, cfg, "2" if args.concurrency == "2" else "1")
    elif args.stage == "single_control":
        run_single_controls(out, cfg)
    else:
        summary = write_audit(cfg, out)
        if summary.get("secret_scan_hits", 0):
            return 3
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

