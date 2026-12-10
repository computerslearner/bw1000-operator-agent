"""Categorized token, retry, anomaly, and cost ledger for Week 4 managed runs."""
from dataclasses import dataclass, field
import json
from pathlib import Path
import time


@dataclass
class RunLedger:
    max_new_candidates: int = 2
    max_tool_calls: int = 24
    max_retries_per_step: int = 3
    started_at: float = field(default_factory=time.time)
    counts: dict[str, int] = field(default_factory=lambda: {
        "model_requests_total": 0,
        "tool_calls_total": 0,
        "candidates_registered": 0,
        "format_errors": 0,
        "length_truncations": 0,
        "transport_errors": 0,
        "admission_waits": 0,
        "compile_or_numeric_fails": 0,
        "state_guard_rejections": 0,
        "human_interventions": 0,
    })
    token_totals: dict[str, int] = field(default_factory=lambda: {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
    })
    wall_costs_sec: dict[str, float] = field(default_factory=lambda: {
        "model_wall_sec": 0.0,
        "evaluate_wall_sec": 0.0,
        "compare_wall_sec": 0.0,
        "profile_wall_sec": 0.0,
    })
    model_calls: list[dict] = field(default_factory=list)
    tool_events: list[dict] = field(default_factory=list)
    anomalies: list[dict] = field(default_factory=list)

    def record_model_call(self, *, step: int, attempt: int, max_tokens: int, finish_reason: str,
                          usage: dict, elapsed_sec: float, response_id: str | None = None,
                          note: str = "") -> None:
        self.counts["model_requests_total"] += 1
        self.wall_costs_sec["model_wall_sec"] += elapsed_sec
        pt = int(usage.get("prompt_tokens", 0) or 0)
        ct = int(usage.get("completion_tokens", 0) or 0)
        tt = int(usage.get("total_tokens", pt + ct) or 0)
        details = usage.get("completion_tokens_details") or {}
        rt = int(usage.get("reasoning_tokens", details.get("reasoning_tokens", 0)) or 0)
        self.token_totals["prompt_tokens"] += pt
        self.token_totals["completion_tokens"] += ct
        self.token_totals["reasoning_tokens"] += rt
        self.token_totals["total_tokens"] += tt
        self.model_calls.append({
            "index": len(self.model_calls) + 1, "step": step, "attempt": attempt,
            "max_tokens": max_tokens, "finish_reason": finish_reason, "response_id": response_id,
            "prompt_tokens": pt, "completion_tokens": ct, "reasoning_tokens": rt, "total_tokens": tt,
            "elapsed_sec": round(elapsed_sec, 4), "note": note,
        })

    def record_anomaly(self, category: str, detail: str, *, step: int = 0, recoverable: bool = True) -> None:
        if category in self.counts:
            self.counts[category] += 1
        self.anomalies.append({"timestamp": time.time(), "step": step, "category": category, "recoverable": recoverable, "detail": detail})

    def record_tool_event(self, name: str, arguments: dict, ok: bool, elapsed_sec: float, summary: str) -> None:
        self.counts["tool_calls_total"] += 1
        self.tool_events.append({
            "index": len(self.tool_events) + 1, "tool": name, "ok": ok,
            "elapsed_sec": round(elapsed_sec, 4),
            "arguments_keys": sorted(arguments.keys()) if isinstance(arguments, dict) else [],
            "summary": summary[:400],
        })

    def to_dict(self) -> dict:
        return {
            "budgets": {"max_new_candidates": self.max_new_candidates, "max_tool_calls": self.max_tool_calls, "max_retries_per_step": self.max_retries_per_step},
            "counts": dict(self.counts),
            "token_totals": dict(self.token_totals),
            "wall_costs_sec": {k: round(v, 4) for k, v in self.wall_costs_sec.items()},
            "total_elapsed_sec": round(time.time() - self.started_at, 4),
            "anomalies": list(self.anomalies),
            "model_calls": list(self.model_calls),
            "tool_events": list(self.tool_events),
        }

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
