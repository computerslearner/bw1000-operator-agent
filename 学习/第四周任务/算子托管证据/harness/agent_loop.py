"""Multi-turn Tool-Calling managed host with truncation expansion and admission lock."""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
import urllib.error, urllib.request

from runner.contract import ROOT
from runner.device_pool import MASKS, choose, scan
from runner.observation import digest
from harness.core_guard import verify_core
from harness.ledger import RunLedger
from harness.tools import ManagedSessionState, TOOL_SCHEMAS

def _default_transport(base_url: str, timeout: int):
    url = base_url.rstrip("/") + "/chat/completions"
    def _send(req_body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if os.environ.get("HLK_MODEL_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["HLK_MODEL_API_KEY"]
        req = urllib.request.Request(url, data=json.dumps(req_body, ensure_ascii=False).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read(4 * 1024 * 1024))
    return _send

def _check_shared_model_admission(base_url: str) -> dict:
    from agent import generation
    from agent.generation_verified import occupancy
    from optimization.jobs import device_slot
    parsed = urlsplit(base_url)
    endpoint = urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))
    key = hashlib.sha256(endpoint.encode("utf-8")).hexdigest()
    lock_dir = generation.RUNS / ".admission"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with device_slot(lock_dir / f"{key}.lock", wait_seconds=30):
        return occupancy(endpoint)

def call_model_with_guards(*, model_cfg: dict, messages: list[dict], tools: list[dict], ledger: RunLedger, step: int = 1, transport_fn=None, admission_fn=None) -> dict:
    base_url = model_cfg.get("base_url", "http://62.234.219.72:8003/v1")
    timeout = int(model_cfg.get("timeout_seconds", 600))
    sender = transport_fn or _default_transport(base_url, timeout)
    admit = admission_fn or (lambda: _check_shared_model_admission(base_url))
    cur_max_tokens = int(model_cfg.get("max_tokens", 8192))
    enable_thinking = bool(model_cfg.get("enable_thinking", True))
    base_thinking_budget = int(model_cfg.get("thinking_token_budget", 2048))
    max_attempts = max(1, ledger.max_retries_per_step + 1)

    last_err = None
    for attempt in range(1, max_attempts + 1):
        try:
            occ = admit()
            if int(occ.get("waiting", 0) or 0) > 0:
                ledger.record_anomaly("admission_waits", f"waiting={occ['waiting']} on step={step} attempt={attempt}", step=step)
                time.sleep(min(10, 2 * attempt))
                continue
        except Exception as exc:
            ledger.record_anomaly("transport_errors", f"Admission probe error: {exc}", step=step)

        req_body = {
            "model": model_cfg["name"], "messages": messages, "max_tokens": cur_max_tokens,
            "temperature": float(model_cfg.get("temperature", 0.3)), "stream": False,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        if enable_thinking:
            t_budget = min(max(base_thinking_budget, cur_max_tokens // 4), cur_max_tokens - 2048)
            if t_budget > 0:
                req_body["thinking_token_budget"] = t_budget
        if tools:
            req_body["tools"] = tools
            req_body["tool_choice"] = "auto"

        t0 = time.time()
        try:
            resp = sender(req_body)
            elapsed = time.time() - t0
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_err = exc
            ledger.record_anomaly("transport_errors", f"HTTP/transport error step={step} attempt={attempt}: {exc}", step=step)
            if attempt < max_attempts:
                time.sleep(min(8, 2 * attempt))
                continue
            raise RuntimeError(f"Model transport failed after {max_attempts} attempts: {exc}") from exc

        choice = (resp.get("choices") or [{}])[0]
        finish_reason = str(choice.get("finish_reason") or "unknown")
        usage = resp.get("usage") or {}
        ledger.record_model_call(step=step, attempt=attempt, max_tokens=cur_max_tokens, finish_reason=finish_reason, usage=usage, elapsed_sec=elapsed, response_id=resp.get("id"), note="length_truncated_retry" if finish_reason == "length" else "")

        if finish_reason == "length":
            new_max = min(32768, cur_max_tokens * 2)
            ledger.record_anomaly("length_truncations", f"Hit max_tokens={cur_max_tokens} step={step} attempt={attempt}; expanding to {new_max}", step=step)
            if attempt < max_attempts and new_max > cur_max_tokens:
                cur_max_tokens = new_max
                continue
            raise RuntimeError(f"Model output still truncated at max_tokens={cur_max_tokens}")

        return choice.get("message") or {}

    raise RuntimeError(f"Exhausted retries on step={step}: {last_err}")

SYSTEM_PROMPT = """You are an autonomous BW1000 GPU operator optimization agent operating under a strict scientific evaluation protocol.
Rules:
1. Call `inspect_history_index` first to inspect parent source code, device limits, evidence_index, and budgets.
2. Read prior evidence or profiles (`read_evidence_slice` / `collect_or_read_profile`) before proposing any kernel edit.
3. Formulate a falsifiable hypothesis grounded in BW1000 hardware (gfx936, wave64, 80 CUs) and measurements. Do NOT repeat configurations already tested in historical evidence that regressed or tied on the same shapes.
4. Submit one general source modification via `validate_and_test_patch` (prefer `edits` with exact `target`/`replacement` strings to prevent diff line-number mismatches, or pass `unified_diff`; you may also adjust `block`/`threads` within runner limits). Shape-specific hardcoding (`if n == ...`) and `torch.sum` fallbacks are strictly forbidden.
5. Call `run_aa_calibration` and, once a candidate passes the correctness gate, call `run_paired_confirmation` to run `screen`, `confirm-1`, and `confirm-2` same-card comparisons.
6. Judge strictly by `g = max(3%, 3*d)` across all 3 windows:
   - Only call `finalize_decision(action="archive_candidate", ...)` if every target shape is stable, zero shapes regressed, and at least one shape achieved 3-window confirmed gain.
   - If a candidate ties, regresses, or fails and budget remains, you may test one refined hypothesis (up to `max_new_candidates`), or conclude cleanly.
   - When no candidate achieves confirmed 3-window gain, call `finalize_decision(action="retain_parent", ...)` with quantitative justification. Retaining the parent baseline when evidence shows tie/regression is a valid, rigorous completion."""

def run_managed_session(config_path: Path, output_dir: Path) -> dict:
    config_path, output_dir = Path(config_path).resolve(), Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty run directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    core_baseline = json.loads(Path(cfg["core_baseline_manifest"]).read_text(encoding="utf-8"))
    verify_core(ROOT, core_baseline)

    cpu_aff = cfg.get("cpu_affinity", [100, 101, 102, 103])
    os.sched_setaffinity(0, set(cpu_aff))

    clean_env = {k: v for k, v in os.environ.items() if k not in MASKS}
    clean_env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT))
    inventory = json.loads(subprocess.check_output([sys.executable, "-m", "runner.device_pool", "--enumerate"], env=clean_env, text=True, cwd=ROOT))
    windows = scan(inventory, samples=5, interval=0.3)
    pci = cfg["pci"]
    selected = choose([r if r["pci_bus_id"] == pci else {**r, "samples": []} for r in windows], min_free_bytes=8 * 2**30, max_busy=10)
    (output_dir / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    (output_dir / "initial_window.json").write_text(json.dumps(windows, indent=2) + "\n", encoding="utf-8")

    frozen_meta = {"created_at_epoch": time.time(), "config_path": str(config_path), "config_sha256": digest(config_path), "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(), "selected_card": selected, "config": cfg}
    (output_dir / "frozen_config.json").write_text(json.dumps(frozen_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "launch_command.txt").write_text(" ".join(sys.argv) + "\n", encoding="utf-8")

    budgets = cfg["budgets"]
    ledger = RunLedger(max_new_candidates=int(budgets["max_new_candidates"]), max_tool_calls=int(budgets["max_tool_calls"]), max_retries_per_step=int(budgets["max_retries_per_step"]))
    state = ManagedSessionState(out_dir=output_dir, task_key=cfg["task_key"], parent_id=cfg["parent_id"], pci=pci, shapes=tuple(cfg["shapes"]), cpu_affinity=list(cpu_aff), ledger=ledger, device_limits_summary=cfg.get("device_limits_summary", {}), parent_plan=dict(cfg.get("parent_plan", {"block": 256, "threads": 128})))
    for item in cfg.get("historical_evidence", []):
        ev_path = ROOT / item["rel_path"]
        if ev_path.is_file():
            state.register_evidence(item["evidence_id"], ev_path, item["kind"], item["summary"])

    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": cfg["task_instruction"]}]
    transcript_path = output_dir / "messages_and_tools.jsonl"
    with transcript_path.open("w", encoding="utf-8") as tf:
        for m in messages:
            tf.write(json.dumps({"event": "init_message", **m}, ensure_ascii=False) + "\n")

    step = 0
    while not state.finished and ledger.counts["tool_calls_total"] < ledger.max_tool_calls:
        step += 1
        if step > ledger.max_tool_calls + 6:
            ledger.record_anomaly("state_guard_rejections", "Exceeded maximum turns without finalize_decision", step=step)
            break
        assistant_msg = call_model_with_guards(model_cfg=cfg["model"], messages=messages, tools=TOOL_SCHEMAS, ledger=ledger, step=step)
        tool_calls = assistant_msg.get("tool_calls") or []
        clean_assistant = {"role": "assistant", "content": assistant_msg.get("content")}
        if tool_calls:
            clean_assistant["tool_calls"] = tool_calls
        messages.append(clean_assistant)
        with transcript_path.open("a", encoding="utf-8") as tf:
            tf.write(json.dumps({"event": "assistant", "step": step, "message": clean_assistant}, ensure_ascii=False) + "\n")

        if not tool_calls:
            nudge = {"role": "user", "content": "Call a registered tool to proceed, or call `finalize_decision` to conclude the session."}
            messages.append(nudge)
            with transcript_path.open("a", encoding="utf-8") as tf:
                tf.write(json.dumps({"event": "system_nudge", "step": step, "message": nudge}, ensure_ascii=False) + "\n")
            continue

        for tc in tool_calls:
            tc_id = tc.get("id", f"call_{step}")
            fn = tc.get("function") or {}
            t_name, raw_args = fn.get("name", ""), fn.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if not isinstance(parsed_args, dict):
                    raise ValueError("tool arguments must decode to JSON object")
            except Exception as exc:
                ledger.record_anomaly("format_errors", f"Malformed tool JSON for {t_name}: {exc}", step=step)
                tool_res = {"ok": False, "category": "tool_json_format_error", "error": f"Invalid JSON arguments: {exc}"}
            else:
                if ledger.counts["tool_calls_total"] >= ledger.max_tool_calls and t_name != "finalize_decision":
                    tool_res = {"ok": False, "error": f"Tool budget ({ledger.max_tool_calls}) reached; call finalize_decision immediately."}
                else:
                    tool_res = state.dispatch_tool(t_name, parsed_args)

            tool_msg = {"role": "tool", "tool_call_id": tc_id, "name": t_name, "content": json.dumps(tool_res, ensure_ascii=False)}
            messages.append(tool_msg)
            with transcript_path.open("a", encoding="utf-8") as tf:
                tf.write(json.dumps({"event": "tool_result", "step": step, "tool": t_name, "result": tool_res}, ensure_ascii=False) + "\n")
            ledger.save(output_dir / "ledger.json")
            if state.finished:
                break

    ledger.save(output_dir / "ledger.json")
    verify_core(ROOT, core_baseline)
    summary = {"finished": state.finished, "decision": state.final_decision, "counts": ledger.counts, "token_totals": ledger.token_totals, "wall_costs_sec": ledger.wall_costs_sec, "core_clean": True}
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    summary = run_managed_session(Path(args.config), Path(args.out))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["finished"]:
        sys.exit(2)

if __name__ == "__main__":
    main()
