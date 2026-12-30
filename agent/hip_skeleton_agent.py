"""Skeleton-guided multi-shape tri-role native HIP optimization agent (`HIP-Forge v3`).

Combines:
- Tri-role isolation (Judge / Coder / isolated Debugger) inspired by EGG,
- Compact hardware-grounded feedback loops inspired by CudaForge,
- BW1000 (`gfx936`, 80 CUs, Wave64, no AGPR) reality via `hip_gfx936_library` skeletons
  plus optional free-form native HIP patches, all guarded by Gate 0 -> 1 -> 2 -> 3.

Zero dependency on uncommitted parallel-session files in `agent/hip_campaign.py` or `agent/hip_roles.py`.
Strictly enforces Cards 4-7 ONLY via `validate_compute_card_selection` (never Cards 0-3).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import statistics
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from optimization.candidates import STORE, CandidateStore
from optimization.hip_compiler import DTKHipccBackend
from optimization.hip_gfx936_library import (
    SKELETON_CATALOG,
    apply_slot_patch,
    describe_skeleton_for_task,
    describe_slots_for_source,
    extract_slots,
    instantiate_skeleton,
    writable_skeleton_knobs,
)
from optimization.hip_feedback import (
    build_repeated_error_escalation,
    build_structured_resource_feedback,
    extract_error_signature,
)
from optimization.hip_isa_pmc import analyze_gfx936_assembly, build_parent_candidate_diff
from optimization.hip_live_runner import (
    LiveBW1000EvaluatorBackend,
    _extract_timing_metrics,
    admit_bw1000_compute_card,
    resolve_numa_local_cpu,
    validate_compute_card_selection,
)
from optimization.hip_compiler import prepare_launch_or_fallback
from optimization.hip_multishape import (
    HIPLaunchSpec,
    MultiShapePortfolio,
    HIPRegimeVariant,
    initialize_portfolio_from_generated_hip,
    load_hip_regime_config,
    partition_task_shapes,
    register_portfolio_bundle,
    validate_custom_split,
)
from optimization.hip_seed_extractor import (
    build_task_abi_contract,
    initialize_portfolio_from_frozen_g0,
)
from optimization.hip_v7_preflight import preflight_hip_variant_v7
from optimization.hip_roofline import compute_shape_roofline
from optimization.shape_gates import assess_windows
from optimization.shape_registry import load_shape_spec, task_shapes
from runner.device_package import LaunchGraph, checked_graph, prepare_launch
from runner.task_registry import get_task_adapter

ABLATION_ARMS = ("full_isa_pmc", "wall_only", "blind_hip", "single_agent")


def load_skill_memory(path: str | Path | None, task_key: str, *, top_k: int = 3) -> list[dict[str, Any]]:
    """Load only verified, task-family-matching skill hints from an explicit read-only JSON file."""
    if not path:
        return []
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = data.get("entries") or []
    matched = [dict(row) for row in entries if task_key in (row.get("families") or [])]
    return matched[: max(0, int(top_k))]


# ---------------------------------------------------------------------------
# Strict xgrammar-compatible JSON Schemas
# ---------------------------------------------------------------------------

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "target_regime_id",
        "hypothesis",
        "preferred_action",
        "target_knobs_json",
        "stop_early",
    ],
    "properties": {
        "target_regime_id": {"type": "string"},
        "hypothesis": {"type": "string"},
        "preferred_action": {"type": "string", "enum": ["instantiate_skeleton", "custom_hip_patch"]},
        "target_knobs_json": {"type": "string"},
        "stop_early": {"type": "boolean"},
    },
}

JUDGE_SPLIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "target_regime_id",
        "hypothesis",
        "preferred_action",
        "target_knobs_json",
        "split_rule_json",
        "stop_early",
    ],
    "properties": {
        "target_regime_id": {"type": "string"},
        "hypothesis": {"type": "string"},
        "preferred_action": {"type": "string", "enum": ["instantiate_skeleton", "custom_hip_patch"]},
        "target_knobs_json": {"type": "string"},
        "split_rule_json": {"type": "string"},
        "stop_early": {"type": "boolean"},
    },
}

JUDGE_SLOT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "target_regime_id",
        "hypothesis",
        "preferred_action",
        "target_knobs_json",
        "stop_early",
    ],
    "properties": {
        "target_regime_id": {"type": "string"},
        "hypothesis": {"type": "string"},
        "preferred_action": {"type": "string", "enum": ["instantiate_skeleton", "slot_patch"]},
        "target_knobs_json": {"type": "string"},
        "stop_early": {"type": "boolean"},
    },
}

JUDGE_SLOT_SPLIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "target_regime_id",
        "hypothesis",
        "preferred_action",
        "target_knobs_json",
        "split_rule_json",
        "stop_early",
    ],
    "properties": {
        "target_regime_id": {"type": "string"},
        "hypothesis": {"type": "string"},
        "preferred_action": {"type": "string", "enum": ["instantiate_skeleton", "slot_patch"]},
        "target_knobs_json": {"type": "string"},
        "split_rule_json": {"type": "string"},
        "stop_early": {"type": "boolean"},
    },
}

CODER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "action",
        "knobs_json",
        "symbol",
        "hip_source",
        "grid_x",
        "grid_y",
        "grid_z",
        "block_x",
        "rationale",
    ],
    "properties": {
        "action": {"type": "string", "enum": ["instantiate_skeleton", "custom_hip_patch"]},
        "knobs_json": {"type": "string"},
        "symbol": {"type": "string"},
        "hip_source": {"type": "string"},
        "grid_x": {"type": "string"},
        "grid_y": {"type": "string"},
        "grid_z": {"type": "string"},
        "block_x": {"type": "integer"},
        "rationale": {"type": "string"},
    },
}

DEBUGGER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "diagnosis",
        "action",
        "knobs_json",
        "symbol",
        "hip_source",
        "grid_x",
        "grid_y",
        "grid_z",
        "block_x",
    ],
    "properties": {
        "diagnosis": {"type": "string"},
        "action": {"type": "string", "enum": ["instantiate_skeleton", "custom_hip_patch"]},
        "knobs_json": {"type": "string"},
        "symbol": {"type": "string"},
        "hip_source": {"type": "string"},
        "grid_x": {"type": "string"},
        "grid_y": {"type": "string"},
        "grid_z": {"type": "string"},
        "block_x": {"type": "integer"},
    },
}

SINGLE_AGENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "target_regime_id",
        "hypothesis",
        "action",
        "knobs_json",
        "symbol",
        "hip_source",
        "grid_x",
        "grid_y",
        "grid_z",
        "block_x",
        "stop_early",
    ],
    "properties": {
        "target_regime_id": {"type": "string"},
        "hypothesis": {"type": "string"},
        "action": {"type": "string", "enum": ["instantiate_skeleton", "custom_hip_patch"]},
        "knobs_json": {"type": "string"},
        "symbol": {"type": "string"},
        "hip_source": {"type": "string"},
        "grid_x": {"type": "string"},
        "grid_y": {"type": "string"},
        "grid_z": {"type": "string"},
        "block_x": {"type": "integer"},
        "stop_early": {"type": "boolean"},
    },
}

CODER_SLOT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "action",
        "knobs_json",
        "slot_id",
        "replacement_code",
        "rationale",
    ],
    "properties": {
        "action": {"type": "string", "enum": ["instantiate_skeleton", "slot_patch"]},
        "knobs_json": {"type": "string"},
        "slot_id": {"type": "string"},
        "replacement_code": {"type": "string"},
        "rationale": {"type": "string"},
    },
}

DEBUGGER_SLOT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "diagnosis",
        "action",
        "knobs_json",
        "slot_id",
        "replacement_code",
    ],
    "properties": {
        "diagnosis": {"type": "string"},
        "action": {"type": "string", "enum": ["instantiate_skeleton", "slot_patch"]},
        "knobs_json": {"type": "string"},
        "slot_id": {"type": "string"},
        "replacement_code": {"type": "string"},
    },
}

GEN_CODER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "hypothesis",
        "symbol",
        "hip_source",
        "block_x",
        "block_y",
        "block_z",
        "grid_x_expr",
        "grid_y_expr",
        "grid_z_expr",
        "shared_bytes_expr",
    ],
    "properties": {
        "hypothesis": {"type": "string"},
        "symbol": {"type": "string"},
        "hip_source": {"type": "string"},
        "block_x": {"type": "integer"},
        "block_y": {"type": "integer"},
        "block_z": {"type": "integer"},
        "grid_x_expr": {"type": "string"},
        "grid_y_expr": {"type": "string"},
        "grid_z_expr": {"type": "string"},
        "shared_bytes_expr": {"type": "string"},
    },
}

GEN_DEBUGGER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "diagnosis",
        "symbol",
        "hip_source",
        "block_x",
        "block_y",
        "block_z",
        "grid_x_expr",
        "grid_y_expr",
        "grid_z_expr",
        "shared_bytes_expr",
    ],
    "properties": {
        "diagnosis": {"type": "string"},
        "symbol": {"type": "string"},
        "hip_source": {"type": "string"},
        "block_x": {"type": "integer"},
        "block_y": {"type": "integer"},
        "block_z": {"type": "integer"},
        "grid_x_expr": {"type": "string"},
        "grid_y_expr": {"type": "string"},
        "grid_z_expr": {"type": "string"},
        "shared_bytes_expr": {"type": "string"},
    },
}

ALL_SCHEMAS: dict[str, dict[str, Any]] = {
    "judge": JUDGE_SCHEMA,
    "judge_slot": JUDGE_SLOT_SCHEMA,
    "judge_slot_split": JUDGE_SLOT_SPLIT_SCHEMA,
    "coder": CODER_SCHEMA,
    "coder_slot": CODER_SLOT_SCHEMA,
    "debugger": DEBUGGER_SCHEMA,
    "debugger_slot": DEBUGGER_SLOT_SCHEMA,
    "gen_coder": GEN_CODER_SCHEMA,
    "gen_debugger": GEN_DEBUGGER_SCHEMA,
    "single_agent": SINGLE_AGENT_SCHEMA,
}

def validate_xgrammar_schema(schema: Mapping[str, Any]) -> list[str]:
    """Fail-closed check that JSON schema uses the strict xgrammar-compatible subset."""
    errs: list[str] = []
    if schema.get("type") != "object":
        errs.append("root type must be 'object'")
    if schema.get("additionalProperties") is not False:
        errs.append("root additionalProperties must be false")
    props = schema.get("properties")
    req = schema.get("required")
    if not isinstance(props, Mapping):
        errs.append("properties must be an object")
        return errs
    if not isinstance(req, list) or not all(isinstance(k, str) for k in req):
        errs.append("required must be a list of strings")
        return errs
    missing = [k for k in req if k not in props]
    if missing:
        errs.append(f"required keys missing from properties: {missing}")
    for k, v in props.items():
        if not isinstance(v, Mapping):
            errs.append(f"property {k!r} must be a schema object")
            continue
        for banned in ("anyOf", "oneOf", "allOf", "patternProperties"):
            if banned in v:
                errs.append(f"property {k!r} uses unsupported xgrammar construct {banned!r}")
        if v.get("type") not in ("string", "integer", "number", "boolean"):
            errs.append(f"property {k!r} must use primitive scalar type, got {v.get('type')!r}")
    return errs


for _name, _sch in ALL_SCHEMAS.items():
    _errs = validate_xgrammar_schema(_sch)
    if _errs:
        raise ValueError(f"schema {_name!r} failed xgrammar validation: {_errs}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, data: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _geomean(vals: Sequence[float]) -> float | None:
    pos = [float(v) for v in vals if v is not None and float(v) > 0.0 and math.isfinite(float(v))]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


# ---------------------------------------------------------------------------
# LLM transport with SHA-256 receipt logging
# ---------------------------------------------------------------------------

@dataclass
class LLMCallResult:
    parsed: dict[str, Any]
    prompt_tokens: int
    completion_tokens: int
    elapsed_s: float
    raw_text: str


class LLMTransport(Protocol):
    def invoke(
        self,
        *,
        role: str,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        schema: Mapping[str, Any],
        receipt_dir: Path,
        max_tokens: int = 4096,
    ) -> LLMCallResult:
        ...


class OpenAICompatTransport:
    """Serialized OpenAI-compatible HTTP client (vLLM Qwen3.8 + xgrammar json_schema)."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8003/v1",
        model: str = "Qwen3.8-Flash-Next",
        temperature: float = 0.2,
        seed: int | None = None,
        timeout_s: float = 300.0,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.timeout_s = timeout_s
        self.max_retries = max(0, int(max_retries))

    def invoke(
        self,
        *,
        role: str,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        schema: Mapping[str, Any],
        receipt_dir: Path,
        max_tokens: int = 4096,
    ) -> LLMCallResult:
        receipt_dir.mkdir(parents=True, exist_ok=True)
        body: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, sort_keys=True)},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": f"hip_skeleton_{role}", "strict": True, "schema": dict(schema)},
            },
        }
        if self.seed is not None:
            body["seed"] = int(self.seed)
        req_sha = _write_json(receipt_dir / "request.json", body)
        state: dict[str, Any] = {
            "role": role,
            "status": "dispatched",
            "request_sha256": req_sha,
            "model": self.model,
            "base_url": self.base_url,
            "timestamp_start": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        _write_json(receipt_dir / "request-state.json", state)

        t0 = time.monotonic()
        resp_raw: bytes | None = None
        last_exc: Exception | None = None
        attempt_errors: list[str] = []
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    resp_raw = resp.read()
                break
            except Exception as exc:
                last_exc = exc
                attempt_errors.append(f"attempt={attempt}: {str(exc)[:200]}")
                state["retry_count"] = attempt
                state["attempt_errors"] = attempt_errors
                _write_json(receipt_dir / "request-state.json", state)
                if attempt < self.max_retries:
                    time.sleep(3.0 * (attempt + 1))
        if resp_raw is None:
            state["status"] = "model_error"
            state["error"] = str(last_exc)[:400]
            _write_json(receipt_dir / "request-state.json", state)
            raise RuntimeError(f"LLM request failed for role={role} after {self.max_retries + 1} attempts: {last_exc}") from last_exc

        elapsed = time.monotonic() - t0
        resp_obj = json.loads(resp_raw.decode("utf-8"))
        resp_sha = _write_json(receipt_dir / "response.json", resp_obj)
        choice = resp_obj["choices"][0]
        finish = choice.get("finish_reason")
        content = choice["message"].get("content") or ""
        usage = resp_obj.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        state.update(
            {
                "status": "complete" if finish != "length" else "model_output_truncated",
                "response_sha256": resp_sha,
                "finish_reason": finish,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "elapsed_s": round(elapsed, 3),
            }
        )
        _write_json(receipt_dir / "request-state.json", state)
        if finish == "length":
            raise ValueError(f"model_output_truncated for role={role} ({ct} tokens)")
        parsed = json.loads(content)
        return LLMCallResult(parsed=parsed, prompt_tokens=pt, completion_tokens=ct, elapsed_s=elapsed, raw_text=content)


class OpenAIResponsesTransport:
    """Serialized OpenAI Responses API HTTP client (`/v1/responses`) with reasoning & strict json_schema.

    Credentials are read strictly from an environment variable (`api_key_env`) and NEVER written to receipts.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        reasoning_effort: str = "high",
        api_key_env: str = "OPENAI_API_KEY",
        extra_headers: Mapping[str, str] | None = None,
        timeout_s: float = 300.0,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.reasoning_effort = str(reasoning_effort or "").strip()
        self.api_key_env = str(api_key_env or "OPENAI_API_KEY")
        self.extra_headers = {str(k): str(v) for k, v in (extra_headers or {}).items()}
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))

    def invoke(
        self,
        *,
        role: str,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        schema: Mapping[str, Any],
        receipt_dir: Path,
        max_tokens: int = 8192,
    ) -> LLMCallResult:
        import os

        receipt_dir.mkdir(parents=True, exist_ok=True)
        user_input = json.dumps(user_payload, ensure_ascii=False, sort_keys=True)
        body: dict[str, Any] = {
            "model": self.model,
            "instructions": system_prompt,
            "input": user_input,
            "store": False,
            "max_output_tokens": int(max_tokens),
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": f"hip_skeleton_{role}",
                    "strict": True,
                    "schema": dict(schema),
                }
            },
        }
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        req_sha = _write_json(receipt_dir / "request.json", body)
        state: dict[str, Any] = {
            "role": role,
            "status": "dispatched",
            "request_sha256": req_sha,
            "model": self.model,
            "wire_api": "responses",
            "reasoning_effort": self.reasoning_effort,
            "base_url": self.base_url,
            "timestamp_start": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        _write_json(receipt_dir / "request-state.json", state)

        endpoint = self.base_url if self.base_url.endswith("/responses") else f"{self.base_url}/responses"
        headers: dict[str, str] = {"Content-Type": "application/json", **self.extra_headers}
        api_key = os.environ.get(self.api_key_env, "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        t0 = time.monotonic()
        resp_raw: bytes | None = None
        last_exc: Exception | None = None
        attempt_errors: list[str] = []
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    resp_raw = resp.read()
                break
            except Exception as exc:
                last_exc = exc
                attempt_errors.append(f"attempt={attempt}: {str(exc)[:200]}")
                state["retry_count"] = attempt
                state["attempt_errors"] = attempt_errors
                _write_json(receipt_dir / "request-state.json", state)
                if attempt < self.max_retries:
                    time.sleep(3.0 * (attempt + 1))
        if resp_raw is None:
            state["status"] = "model_error"
            state["error"] = str(last_exc)[:400]
            _write_json(receipt_dir / "request-state.json", state)
            raise RuntimeError(f"Responses API failed for role={role} after {self.max_retries + 1} attempts: {last_exc}") from last_exc

        elapsed = time.monotonic() - t0
        resp_obj = json.loads(resp_raw.decode("utf-8"))
        resp_sha = _write_json(receipt_dir / "response.json", resp_obj)
        api_status = resp_obj.get("status")
        usage = resp_obj.get("usage") or {}
        pt = int(usage.get("input_tokens") or 0)
        ct = int(usage.get("output_tokens") or 0)
        rt = int((usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)
        parts = [
            part["text"]
            for item in (resp_obj.get("output") or [])
            if item.get("type") == "message"
            for part in (item.get("content") or [])
            if part.get("type") == "output_text"
        ]
        content = "".join(parts)
        state.update(
            {
                "status": "complete" if (api_status == "completed" and content) else f"responses_{api_status}",
                "response_sha256": resp_sha,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "reasoning_tokens": rt,
                "elapsed_s": round(elapsed, 3),
            }
        )
        _write_json(receipt_dir / "request-state.json", state)
        if api_status != "completed" or not content:
            raise RuntimeError(
                f"Responses API incomplete for role={role}: status={api_status} details={resp_obj.get('incomplete_details')}"
            )
        parsed = json.loads(content)
        return LLMCallResult(parsed=parsed, prompt_tokens=pt, completion_tokens=ct, elapsed_s=elapsed, raw_text=content)


# ---------------------------------------------------------------------------
# Strict ablation-safe prompt payload builders
# ---------------------------------------------------------------------------

def _sanitize_isa(isa: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isa:
        return None
    keep = (
        "vgpr_count",
        "sgpr_count",
        "scratch_spill_bytes",
        "vgpr_spill_count",
        "lds_bytes",
        "lds_total_bytes",
        "v_mmac_count",
        "v_mmac_f16_count",
        "v_mmac_f32_count",
        "lds_read_vec_ratio",
        "dwordx4_ratio",
        "global_store_dwordx4_ratio",
        "sfu_op_count",
        "isa_flags",
    )
    return {k: isa[k] for k in keep if k in isa}


def _sanitize_pmc(pmc: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not pmc:
        return None
    kernels = pmc.get("kernels") or []
    k0 = kernels[0] if kernels else pmc
    keep = ("kernel_time_us", "l1_stall_pct", "l2_hit_pct", "l2_read_amplification", "l2_write_amplification")
    return {k: k0[k] for k in keep if k in k0}


def compute_adaptive_rounds(num_regimes: int) -> int:
    """Allocate round budget proportionally to the operator's active regime count."""
    n = max(1, int(num_regimes))
    if n <= 3:
        return 6
    if n == 4:
        return 8
    if n == 5:
        return 9
    return 10


def _pick_non_cooled_regime(
    grouped: Mapping[str, Sequence[Mapping[str, Any]]],
    regime_state: Mapping[str, Mapping[str, Any]],
    non_cooled: Sequence[str],
) -> str:
    """Pick the highest-headroom non-cooled regime: unpromoted first, then ISA defects, then latency."""
    def _score(rid: str) -> tuple[int, int, float]:
        st = regime_state.get(rid) or {}
        unpromoted = 1 if int(st.get("promoted_count", 0)) == 0 else 0
        isa = st.get("isa") or {}
        isa_defects = len(isa.get("isa_flags") or ()) if isinstance(isa, Mapping) else 0
        timings = st.get("shape_timings") or {}
        max_us = 0.0
        for m in timings.values():
            if isinstance(m, Mapping):
                u = m.get("g0_median_us")
                sp_g0 = m.get("min_speedup_vs_g0")
                if u is not None:
                    cur_u = float(u) / float(sp_g0) if (sp_g0 and float(sp_g0) > 0) else float(u)
                    max_us = max(max_us, cur_u)
        return (unpromoted, isa_defects, max_us)

    return max(non_cooled, key=_score)


def _unlocked_slot_ids_for_regime(
    task_key: str,
    hip_source: str,
    st: Mapping[str, Any],
    *,
    core_slot_fail_cap: int = 2,
    epilogue_slot_fail_cap: int = 1,
) -> set[str]:
    """Return currently unlocked `@SLOT` IDs for a regime based on tier and failure history."""
    if int(st.get("promoted_count", 0)) < 1 or not hip_source:
        return set()
    slots = extract_slots(hip_source)
    if not slots:
        return set()
    skel_attempts = int(st.get("skeleton_attempts", 0))
    min_skel_epilogue = 2 if task_key in ("matmul_v1", "matmul_bias_silu_v1") else 1
    slot_failures = st.get("slot_failures") or {}
    unlocked: set[str] = set()
    for sid, info in slots.items():
        tier = str(info.get("tier", "epilogue"))
        fails = int(slot_failures.get(sid, 0))
        if tier == "core":
            if core_slot_fail_cap <= 0 or fails < core_slot_fail_cap:
                unlocked.add(sid)
        else:
            if skel_attempts >= min_skel_epilogue and (epilogue_slot_fail_cap <= 0 or fails < epilogue_slot_fail_cap):
                unlocked.add(sid)
    return unlocked


def _compute_optimization_headroom(
    *,
    promoted_count: int,
    isa: Mapping[str, Any] | None,
    pmc: Mapping[str, Any] | None,
    last_gain: float | None,
    time_share_pct: float,
    conflict_signal: Mapping[str, Any] | None = None,
    roofline: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute transparent, threshold-free optimization headroom strictly from measured signals."""
    score = 0
    reasons: list[str] = []
    if promoted_count == 0:
        score += 5
        reasons.append("unpromoted_base")
    if conflict_signal:
        score += 4
        reasons.append("pareto_conflict_needs_split")

    # Roofline is an observable hardware signal and is only passed by the
    # full_isa_pmc arm.  The thresholds are scheduling hints, never Gate 2/3
    # criteria or a fixed business speedup target.
    if roofline and roofline.get("observed", True):
        min_util = roofline.get("min_roof_util")
        avg_wave = roofline.get("avg_wave_eff")
        if min_util is not None:
            min_util = float(min_util)
            if min_util < 0.45:
                score += 4; reasons.append("roofline:low_util")
            elif min_util < 0.70:
                score += 2; reasons.append("roofline:mid_util")
            elif min_util >= 0.88 and not flags:
                score -= 1; reasons.append("near_roofline_peak")
        if avg_wave is not None and float(avg_wave) < 0.80:
            score += 3; reasons.append("wave_quantization:low_tail_util")

    flags = list((isa or {}).get("isa_flags") or ())
    if flags:
        score += min(6, 2 * len(flags))
        for fl in flags[:4]:
            reasons.append(f"isa:{fl}")

    if pmc:
        l1_stall = pmc.get("l1_stall_pct")
        l2_hit = pmc.get("l2_hit_pct")
        l2_r_amp = pmc.get("l2_read_amplification")
        l2_w_amp = pmc.get("l2_write_amplification")
        if l1_stall is not None and float(l1_stall) >= 5.0:
            score += 2
            reasons.append(f"pmc:l1_stall={float(l1_stall):.1f}%")
        if l2_r_amp is not None and float(l2_r_amp) >= 1.5:
            score += 2
            reasons.append(f"pmc:l2_read_amp={float(l2_r_amp):.2f}")
        if l2_w_amp is not None and float(l2_w_amp) >= 1.5:
            score += 2
            reasons.append(f"pmc:l2_write_amp={float(l2_w_amp):.2f}")
        if l2_hit is not None and float(l2_hit) <= 40.0:
            score += 1
            reasons.append(f"pmc:l2_hit={float(l2_hit):.1f}%")

    if last_gain is not None:
        if last_gain >= 1.05:
            score += 2
            reasons.append(f"recent_gain:+{(last_gain - 1.0) * 100.0:.1f}%")
        elif promoted_count >= 1 and last_gain < 1.01 and not flags:
            score -= 2
            reasons.append("diminishing_returns")

    if time_share_pct >= 25.0:
        score += 1
        reasons.append(f"time_share:{time_share_pct:.1f}%")

    tier = "high" if score >= 4 else ("medium" if score >= 2 else "low")
    return {"tier": tier, "score": score, "reasons": reasons}


def build_judge_payload(
    *,
    arm: str,
    task_key: str,
    round_idx: int,
    max_rounds: int,
    grouped_shapes: Mapping[str, Sequence[Mapping[str, Any]]],
    regime_state: Mapping[str, dict[str, Any]],
    history: Sequence[Mapping[str, Any]],
    cooldown_failures: int = 2,
    enable_extended_catalog: bool = False,
    catalog_seed: int | None = None,
) -> dict[str, Any]:
    """Construct arm-filtered observation payload with ZERO leakage for `blind_hip` & `wall_only`."""
    # Precompute recent marginal gain trend and total estimated latency across regimes (non-blind arms only)
    last_gain_map: dict[str, float] = {}
    attempts_map: dict[str, int] = {}
    for item in history:
        hrid = item.get("regime_id")
        if not hrid:
            continue
        hrid_s = str(hrid)
        attempts_map[hrid_s] = attempts_map.get(hrid_s, 0) + 1
        if item.get("outcome") == "promoted":
            gp = item.get("regime_geomean_vs_parent")
            if gp is not None:
                last_gain_map[hrid_s] = float(gp)
            elif item.get("regime_geomean_vs_g0") is not None:
                last_gain_map[hrid_s] = float(item["regime_geomean_vs_g0"])

    regime_totals: dict[str, float] = {}
    if arm in ("wall_only", "full_isa_pmc"):
        for rid in grouped_shapes:
            timings = (regime_state.get(rid) or {}).get("shape_timings") or {}
            tot = 0.0
            for m in timings.values():
                if not isinstance(m, Mapping):
                    continue
                u = m.get("g0_median_us")
                sp_g0 = m.get("min_speedup_vs_g0")
                if u is not None:
                    tot += float(u) / float(sp_g0) if (sp_g0 and float(sp_g0) > 0) else float(u)
            regime_totals[rid] = tot
    grand_total_us = sum(regime_totals.values())

    regimes_view: list[dict[str, Any]] = []
    for rid, rows in grouped_shapes.items():
        st = regime_state.get(rid) or {}
        cf = int(st.get("consecutive_failures", 0))
        prom_cnt = int(st.get("promoted_count", 0))
        entry: dict[str, Any] = {
            "regime_id": rid,
            "shapes": [{"shape_id": r["shape_id"], "dims": r["values"]} for r in rows],
            "promoted_count": prom_cnt,
            "consecutive_failures": cf,
            "attempts_so_far": attempts_map.get(rid, 0),
            "cooldown": bool(cooldown_failures > 0 and cf >= cooldown_failures),
            "current_knobs": writable_skeleton_knobs(task_key, st.get("current_knobs"),
                                                       extended_catalog=enable_extended_catalog, catalog_seed=catalog_seed),
            "already_tried_knobs": [writable_skeleton_knobs(task_key, v, extended_catalog=enable_extended_catalog,
                                                            catalog_seed=catalog_seed)
                                    for v in list(st.get("tried_knobs") or [])[-8:]],
        }
        if st.get("conflict_signal"):
            entry["conflict_signal"] = st["conflict_signal"]
        time_share = 0.0
        if arm in ("wall_only", "full_isa_pmc"):
            timings = st.get("shape_timings") or {}
            entry["shape_timings"] = timings
            max_us = 0.0
            total_us = regime_totals.get(rid, 0.0)
            min_pt: float | None = None
            for m in timings.values():
                if not isinstance(m, Mapping):
                    continue
                cur_pt = m.get("est_vs_pytorch", m.get("vs_pytorch_speedup"))
                if cur_pt is not None:
                    val_pt = float(cur_pt)
                    min_pt = val_pt if min_pt is None else min(min_pt, val_pt)
                u = m.get("g0_median_us")
                sp_g0 = m.get("min_speedup_vs_g0")
                if u is not None:
                    cur_u = float(u) / float(sp_g0) if (sp_g0 and float(sp_g0) > 0) else float(u)
                    max_us = max(max_us, cur_u)
            time_share = (total_us / grand_total_us * 100.0) if grand_total_us > 0 else 0.0
            entry["max_median_us"] = round(max_us, 2)
            entry["total_median_us"] = round(total_us, 2)
            entry["est_time_share_pct"] = round(time_share, 1)
            if min_pt is not None:
                entry["min_est_vs_pytorch"] = round(min_pt, 4)
            if rid in last_gain_map:
                entry["last_gain_vs_parent"] = round(last_gain_map[rid], 4)
            if st.get("flat_stagnation_signal"):
                entry["flat_stagnation_signal"] = st["flat_stagnation_signal"]
        if arm == "full_isa_pmc":
            san_isa = _sanitize_isa(st.get("isa"))
            san_pmc = _sanitize_pmc(st.get("pmc"))
            entry["static_isa"] = san_isa
            entry["pmc"] = san_pmc
            # Derive roofline only for the evidence-bearing arm.  Shape IDs,
            # dimensions and timings remain the same observations already
            # visible to this arm.  Blind and wall-only payloads never receive
            # these keys.
            roof_rows: list[dict[str, Any]] = []
            for row in rows:
                sid = str(row["shape_id"])
                tm = (timings if isinstance(timings, Mapping) else {}).get(sid) or {}
                med = tm.get("g0_median_us", tm.get("median_us")) if isinstance(tm, Mapping) else None
                grid = tm.get("grid_blocks") if isinstance(tm, Mapping) else None
                precision = str((st.get("current_knobs") or {}).get("precision") or "")
                if med is not None:
                    roof_rows.append(compute_shape_roofline(task_key, row["values"], float(med), grid_blocks=grid, precision=precision))
            if roof_rows:
                utils = [float(x["roof_util"]) for x in roof_rows if x.get("roof_util") is not None]
                waves = [float(x["wave_eff"]) for x in roof_rows if x.get("wave_eff") is not None]
                bottlenecks = [str(x["bottleneck"]) for x in roof_rows if x.get("bottleneck")]
                roof = {
                    "min_roof_util": round(min(utils), 6) if utils else None,
                    "avg_wave_eff": round(sum(waves) / len(waves), 6) if waves else None,
                    "bottleneck_hint": max(set(bottlenecks), key=bottlenecks.count) if bottlenecks else None,
                    "observed": any(isinstance((timings if isinstance(timings, Mapping) else {}).get(str(r["shape_id"])), Mapping) and ((timings if isinstance(timings, Mapping) else {}).get(str(r["shape_id"]) or {}).get("grid_blocks") is not None) for r in rows),
                    "shapes": roof_rows,
                }
                entry["roofline"] = roof
            else:
                roof = None
            entry["optimization_headroom"] = _compute_optimization_headroom(
                promoted_count=prom_cnt,
                isa=san_isa,
                pmc=san_pmc,
                last_gain=last_gain_map.get(rid),
                time_share_pct=time_share,
                conflict_signal=st.get("conflict_signal"),
                roofline=roof,
            )
        regimes_view.append(entry)

    # Filter history strictly by arm so no forbidden metrics sneak through past summaries
    hist_view: list[dict[str, Any]] = []
    for item in history[-12:]:
        h: dict[str, Any] = {
            "round": item.get("round"),
            "regime_id": item.get("regime_id"),
            "action": item.get("action"),
            "knobs": writable_skeleton_knobs(task_key, item.get("knobs"),
                                             extended_catalog=enable_extended_catalog, catalog_seed=catalog_seed),
            "outcome": item.get("outcome"),
        }
        if arm in ("wall_only", "full_isa_pmc"):
            h["regime_geomean_vs_g0"] = item.get("regime_geomean_vs_g0")
            if item.get("regime_geomean_vs_parent") is not None:
                h["regime_geomean_vs_parent"] = item.get("regime_geomean_vs_parent")
        if arm == "full_isa_pmc":
            h["numeric_precision_hint"] = item.get("numeric_precision_hint")
            h["isa_diff"] = item.get("isa_diff")
        hist_view.append(h)

    return {
        "task_key": task_key,
        "arm": arm,
        "round": round_idx,
        "max_rounds": max_rounds,
        "hardware": {"arch": "gfx936", "product": "BW1000_H", "compute_units": 80, "wavefront": 64, "lds_bytes": 65536, "agpr": False},
        "skeleton": describe_skeleton_for_task(task_key, extended_catalog=enable_extended_catalog, catalog_seed=catalog_seed),
        "catalog_track": ("composable" if catalog_seed is not None else
                          "B_extended" if enable_extended_catalog else "A_fair_v7"),
        "enable_extended_catalog": bool(enable_extended_catalog),
        "regimes": regimes_view,
        "recent_history": hist_view,
    }


def build_coder_payload(
    *,
    task_key: str,
    regime_id: str,
    shapes: Sequence[Mapping[str, Any]],
    judge_decision: Mapping[str, Any],
    parent_knobs: Mapping[str, Any] | None,
    enable_patch_refine: bool = False,
    enable_slot_patch: bool = False,
    parent_hip_source: str | None = None,
    parent_primitive_id: str | None = None,
    allowed_slot_ids: set[str] | frozenset[str] | None = None,
    recent_isa_diff: Mapping[str, Any] | None = None,
    verified_skill_hints: Sequence[Mapping[str, Any]] | None = None,
    enable_extended_catalog: bool = False,
    catalog_seed: int | None = None,
) -> dict[str, Any]:
    """Coder payload intentionally excludes isolated Debugger diagnostics."""
    payload: dict[str, Any] = {
        "task_key": task_key,
        "regime_id": regime_id,
        "shapes": [{"shape_id": r["shape_id"], "dims": r["values"]} for r in shapes],
        "hypothesis": judge_decision.get("hypothesis", ""),
        "preferred_action": judge_decision.get("preferred_action", "instantiate_skeleton"),
        "target_knobs_json": judge_decision.get("target_knobs_json", "{}"),
        "parent_knobs": writable_skeleton_knobs(task_key, dict(parent_knobs or {}),
                                                 extended_catalog=enable_extended_catalog, catalog_seed=catalog_seed),
        "skeleton": describe_skeleton_for_task(task_key, extended_catalog=enable_extended_catalog, catalog_seed=catalog_seed),
        "catalog_track": ("composable" if catalog_seed is not None else
                          "B_extended" if enable_extended_catalog else "A_fair_v7"),
        "enable_extended_catalog": bool(enable_extended_catalog),
    }
    if enable_slot_patch and parent_hip_source:
        slots = describe_slots_for_source(parent_hip_source, allowed_slot_ids=allowed_slot_ids)
        if slots:
            payload["slot_patch_mode"] = True
            payload["parent_primitive_id"] = parent_primitive_id or ""
            payload["editable_slots"] = slots
            return payload
    if enable_patch_refine and parent_hip_source:
        payload["two_stage_patch_refine"] = True
        payload["parent_primitive_id"] = parent_primitive_id or ""
        payload["current_hip_source"] = parent_hip_source[:12000]
    if recent_isa_diff:
        payload["recent_isa_diff"] = dict(recent_isa_diff)
    if verified_skill_hints:
        payload["verified_skill_hints"] = [dict(v) for v in verified_skill_hints]
    return payload


def build_debugger_payload(
    *,
    task_key: str,
    regime_id: str,
    shapes: Sequence[Mapping[str, Any]],
    failed_stage: str,
    failure_diagnostic: str,
    failing_action: str,
    failing_knobs: Mapping[str, Any] | None,
    failing_hip_source: str,
    failing_slot_id: str = "",
    failing_replacement_code: str = "",
    editable_slots: Sequence[Mapping[str, str]] | None = None,
    enable_extended_catalog: bool = False,
    catalog_seed: int | None = None,
    repeated_error_escalation: Mapping[str, Any] | None = None,
    resource_feedback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Isolated Debugger sees exact compiler/numeric/witness error without polluting Judge/Coder."""
    payload: dict[str, Any] = {
        "task_key": task_key,
        "regime_id": regime_id,
        "shapes": [{"shape_id": r["shape_id"], "dims": r["values"]} for r in shapes],
        "failed_stage": failed_stage,
        "failure_diagnostic": failure_diagnostic[:1800],
        "failing_action": failing_action,
        "failing_knobs": writable_skeleton_knobs(task_key, dict(failing_knobs or {}),
                                                  extended_catalog=enable_extended_catalog, catalog_seed=catalog_seed),
        "failing_hip_source": failing_hip_source[:4000],
        "skeleton": describe_skeleton_for_task(task_key, extended_catalog=enable_extended_catalog, catalog_seed=catalog_seed),
        "catalog_track": ("composable" if catalog_seed is not None else
                          "B_extended" if enable_extended_catalog else "A_fair_v7"),
        "enable_extended_catalog": bool(enable_extended_catalog),
    }
    if failing_slot_id or editable_slots:
        payload["failing_slot_id"] = failing_slot_id
        payload["failing_replacement_code"] = failing_replacement_code[:2000]
        payload["editable_slots"] = list(editable_slots or ())
    if repeated_error_escalation:
        payload["repeated_error_escalation"] = dict(repeated_error_escalation)
    if resource_feedback:
        payload["resource_feedback"] = dict(resource_feedback)
    return payload


SYSTEM_JUDGE = (
    "You are the Judge role in a BW1000 (gfx936, 80 CUs, Wave64, no AGPR) multi-shape HIP kernel optimizer. "
    "Pick ONE target_regime_id with the highest true optimization headroom based strictly on the provided evidence (NO fixed speedup target threshold). "
    "Rank candidates primarily by optimization_headroom (tier/score/reasons from ISA defects, PMC stalls/amplification, measured roofline utilization and wave quantization, and recent marginal gain vs parent), then unpromoted_base (promoted_count == 0), using est_time_share_pct / total_median_us as tie-breakers — do NOT waste rounds on regimes showing diminishing_returns while higher-headroom regimes exist. "
    "NEVER pick a regime with cooldown=true while any non-cooled regime exists. "
    "NEVER repeat a knob dict already listed in that regime's already_tried_knobs. "
    "Follow skeleton.hardware_notes and put concrete JSON knob overrides in target_knobs_json matching skeleton.allowed_knobs. "
    "Never invent unmeasured counters. Keep internal reasoning concise and focused on the reported headroom. Output strictly valid JSON matching the schema."
)

SYSTEM_CODER = (
    "You are the Coder role in a BW1000 (gfx936, Wave64, no AGPR) multi-shape HIP optimizer. "
    "Prefer action='instantiate_skeleton' with valid knobs_json from skeleton.allowed_knobs (leaving hip_source='', grid_x/y/z='', block_x=64). "
    "Only use action='custom_hip_patch' when you need custom HIP logic beyond the skeleton. "
    "Output strictly valid JSON matching the schema."
)

SYSTEM_JUDGE_SPLIT = (
    SYSTEM_JUDGE
    + " You may optionally split an oversized multi-shape regime with large FLOP/K variance OR an active conflict_signal "
    "(where some shapes gained and others regressed vs parent) using split_rule_json "
    "(monotonic inequality only, e.g. '{\"parent_regime\":\"wide_long_k\",\"child_regime\":\"wide_large_k\",\"expr\":\"K\",\"op\":\">\",\"threshold\":1024}'). "
    "When a regime reports conflict_signal with gain_shapes and loss_shapes, prefer emitting split_rule_json to separate them so both keep their fastest kernel. "
    "Also when conflict_signal reports conflict_kind='outlier_unstable' with gain_shapes and outlier_shapes, prefer emitting split_rule_json to isolate the noisy outlier_shapes so the stable gain_shapes promote cleanly. "
    "Leave split_rule_json='' when no split is needed; NEVER use '=='."
)

_SLOT_JUDGE_CLAUSE = (
    " In HIP-Forge v7, once a regime already has promoted_count >= 1 and exposes unlocked editable_slots, "
    "prioritize tier='core' slots (e.g. ELEMENTWISE_MAIN_LOOP, REDUCE_MAIN_LOOP, LAYERNORM_STATS_REDUCE, GEMM_K_LOOP_SCHEDULE) "
    "with preferred_action='slot_patch' (target_knobs_json='{}') when PMC/ISA signals show memory stalls, loop overhead, or unhoisted branches "
    "to surpass the skeleton library ceiling. Only use tier='epilogue' slots after core skeleton knobs and core slots are explored."
)

SYSTEM_JUDGE_SLOT = SYSTEM_JUDGE + _SLOT_JUDGE_CLAUSE
SYSTEM_JUDGE_SLOT_SPLIT = SYSTEM_JUDGE_SPLIT + _SLOT_JUDGE_CLAUSE

SYSTEM_CODER_PATCH = (
    "You are the Coder role in a two-stage BW1000 (gfx936, Wave64, no AGPR) multi-shape HIP optimizer. "
    "Stage 1 (when parent_knobs is empty): choose action='instantiate_skeleton' with valid knobs_json. "
    "Stage 2 (when two_stage_patch_refine=true and current_hip_source is provided): either test a stronger skeleton knob set "
    "OR emit action='custom_hip_patch' with a complete compilable HIP kernel refined from current_hip_source "
    "(keep the EXACT extern \"C\" __global__ void <symbol>(...) pointer-only ABI and HIP_DIM_* macros; "
    "launch grid_x/y/z expressions allow ONLY integers, axes, +, -, *, //, ceildiv(a,b), min, max — NEVER / or >>; "
    "never hardcode literal dims, never use CUDA __shfl_*_sync or 0xffffffff, and never redefine hlk_* helpers). "
    "Output strictly valid JSON matching the schema."
)

SYSTEM_CODER_SLOT = (
    "You are the Coder role in HIP-Forge v7 (tiered core & epilogue slot patching for BW1000 gfx936, Wave64, no AGPR). "
    "The parent skeleton ABI, extern \"C\" signature, and launch spec are LOCKED outside the slot. "
    "When preferred_action='slot_patch' and editable_slots is non-empty, pick ONE slot_id strictly from editable_slots "
    "(strongly prefer tier='core' loop/memory/schedule slots over tier='epilogue' slots when both appear) and provide ONLY "
    "the C++/HIP body in replacement_code (leaving knobs_json='{}'). For core slots, target real gfx936 bottlenecks: "
    "batched uint4 MLP loads / __builtin_nontemporal_load/store on streaming elementwise, unrolled dual-accumulator reduction loops, "
    "hoisting full_mn&&aligned_ab outside double_buffer K loops, #pragma unroll 2, or __builtin_amdgcn_sched_barrier(0). "
    "Otherwise emit action='instantiate_skeleton' with untried knobs_json from skeleton.allowed_knobs (leaving slot_id='', replacement_code=''). "
    "NEVER use #define/#undef/#include, redefine hlk_* helpers, emit extern \"C\"/__global__, or use CUDA __shfl_*_sync / 0xffffffff. "
    "Output strictly valid JSON matching the schema."
)

SYSTEM_DEBUGGER_SLOT = (
    "You are the isolated Debugger role for HIP-Forge v5 slot patches on BW1000 (gfx936, Wave64, no AGPR). "
    "Repair ONLY the failing slot_patch error using failure_diagnostic and editable_slots: "
    "either return action='slot_patch' with fixed replacement_code for failing_slot_id, "
    "or fall back safely to action='instantiate_skeleton' with valid knobs_json. "
    "Never emit extern \"C\"/__global__, CUDA __shfl_*_sync / 0xffffffff, or redefine hlk_* helpers. "
    "Output strictly valid JSON matching the schema."
)

SYSTEM_DEBUGGER = (
    "You are the isolated Debugger role for BW1000 (gfx936, Wave64, no AGPR) HIP kernels. "
    "Repair ONLY the failing gate error using failure_diagnostic. "
    "For numeric drift on wide ReduceSum (>1e-5), switch accum_mode to 'kahan_f32' or 'fp64'. "
    "For MatMul+Bias+SiLU dual-rounding failures (e.g. s59007 / s2026), switch precision to 'f32_mmac' with b_layout='transposed_vec2', pad_a=2, pad_b=2. "
    "For misaligned tile/pad ValueErrors, align bm/bn to wm*16/wn*16 and pad to 4 (f16 transposed_vec4), 8 (row_major), or 2 (f32 transposed_vec2). "
    "When repairing custom_hip_patch, preserve the exact extern \"C\" kernel symbol/signature and use ONLY // (never / or >>) in grid_x/y/z. "
    "Output strictly valid JSON matching the schema."
)

SYSTEM_SINGLE = (
    "You are a single-agent BW1000 (gfx936, 80 CUs, Wave64, no AGPR) multi-shape HIP kernel optimizer. "
    "Prioritize regimes with promoted_count == 0 and NEVER repeat a knob dict already listed in already_tried_knobs. "
    "In one step choose target_regime_id, hypothesis, and emit action='instantiate_skeleton' (with knobs_json) or 'custom_hip_patch'. "
    "Output strictly valid JSON matching the schema."
)

_CAPABILITY_COMMON = (
    "Preserve the task ABI and its numerical and launch contracts. Use current evidence only. "
    "Never specialize source or launch to a shape label or exact shape tuple. "
    "Target is BW1000 (gfx936, Wave64): use __shfl_xor(val, offset, 64) starting at offset 32 (never CUDA __shfl_*_sync). "
    "Reference HIP_DIM_* macros instead of hardcoded dimension constants; launch expressions must use plain integer "
    "arithmetic and ceildiv (no sizeof, no attribute access). Do not redefine built-in vector typedefs or pre-included hlk_* helpers. "
    "For a catalog action, provide every required knob and only writable values. "
    "Treat unavailable observations as missing. Return JSON matching the schema."
)
_CAPABILITY_PROMPTS = {
    "judge": "Choose a regime using the observed diagnostics. State a testable hypothesis.",
    "coder": "Construct one legal candidate that tests the given hypothesis.",
    "debugger": "Use the failure evidence to repair the candidate at the failed gate.",
    "single_agent": "Choose a regime, diagnose a bottleneck, and construct one legal candidate.",
    "gen_coder": "Create a native HIP parent from the task contract using the exact required symbol and signature.",
    "gen_debugger": "Repair the initial HIP parent using the observed error and the required signature.",
}


def _role_prompt(role: str, legacy: str, catalog_seed: int | None) -> str:
    if catalog_seed is None:
        return legacy
    prompt = _CAPABILITY_PROMPTS[role] + " " + _CAPABILITY_COMMON
    if role in ("gen_coder", "gen_debugger"):
        prompt += " " + _GEN_HLK_HELPERS_DOC
    return prompt


_GEN_HLK_HELPERS_DOC = (
    "Pre-included gfx936 Wave64 device helpers (DO NOT redefine them): "
    "hlk_f16_to_f32(__half), hlk_f32_to_f16_rn(float), hlk_wave64_sum_f32(float), "
    "hlk_wave64_max_f32(float), hlk_block_sum_f32(float, float* smem16), "
    "hlk_block_max_f32(float, float* smem16), hlk_kahan_add_f32(float& sum, float& comp, float val), "
    "hlk_wave64_sum_f64(double), hlk_block_sum_f64(double, double* smem16), "
    "hlk_dual_round_bias_silu_f16(float acc_f32, __half bias_h), hlk_is_aligned16(const void*), "
    "hlk_mmac_f32_16x16x16_f16(hlk_f16x4 va, hlk_f16x4 vb, hlk_f32x4 vc), "
    "hlk_mmac_f32_16x16x8_f32(hlk_f32x2 va, hlk_f32x2 vb, hlk_f32x4 vc)."
)

SYSTEM_GEN_CODER = (
    "You are the Round-0 Generation Coder in HIP-Forge v6 (unified from-scratch generation + optimization on BW1000 gfx936, "
    "80 CUs, Wave64=64 threads/wave, 65536 B max LDS, NO AGPR). "
    "Generate a clean, correct, multi-shape native HIP kernel (`candidate_0`) directly from the mathematical contract "
    "that passes ALL shapes (including odd/unaligned tail shapes) without any TileLang or Frozen G0 dependency. "
    "Strict rules: "
    "1) Use the EXACT `extern \"C\" __global__ void <required_symbol>(...)` pointer-only parameter list verbatim. "
    "2) Use compile-time macros `HIP_NUMEL` and `HIP_DIM_*` (e.g. `HIP_DIM_M`, `HIP_DIM_N`, `HIP_DIM_K`); NEVER hardcode literal shape sizes. "
    "3) Launch expressions (`grid_x_expr`, `grid_y_expr`, `grid_z_expr`, `shared_bytes_expr`) allow ONLY integer literals, axis names, "
    "`+`, `-`, `*`, `//`, `ceildiv(a, b)`, `min`, `max` — NEVER `/` or `>>`. "
    "4) NEVER use CUDA `__shfl_*_sync`, `0xffffffff`, `wmma`, `cp.async`, or warp=32 assumptions; NEVER redefine `hlk_*` helpers. "
    "5) Prioritize 100% numerical correctness across all 10 shapes (e.g. FP64 or Kahan accumulation for wide ReduceSum, exact intermediate FP16 rounding for Residual+RMSNorm and MatMul+Bias+SiLU). "
    "Output strictly valid JSON matching the schema."
)

SYSTEM_GEN_DEBUGGER = (
    "You are the isolated Round-0 Generation Debugger in HIP-Forge v6 on BW1000 (gfx936, Wave64, no AGPR). "
    "Repair ONLY the failing Gate 0/1/2 error in `candidate_0` using `failure_diagnostic` so all 10 shapes pass strictly. "
    "Preserve the exact `extern \"C\" __global__ void <required_symbol>(...)` signature, use ONLY `//` and `ceildiv` in launch expressions "
    "(never `/` or `>>`), never hardcode literal shape dims, and never use CUDA `__shfl_*_sync` / `0xffffffff` or redefine `hlk_*`. "
    "Keep internal reasoning concise and focused strictly on the reported error; do not enumerate unchanged shapes or emit dead alternatives. "
    "Output strictly valid JSON matching the schema."
)


def build_gen_coder_payload(
    *,
    task_key: str,
    required_symbol: str,
    abi: Any,
    shapes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    sig_params = ", ".join(f"{a.c_type} __restrict__ {a.name}" for a in abi.args)
    return {
        "task_key": task_key,
        "required_symbol": required_symbol,
        "required_signature": f'extern "C" __global__ void {required_symbol}({sig_params})',
        "axes": list(abi.axes),
        "args": [{"name": a.name, "role": a.role, "dtype": a.dtype, "c_type": a.c_type, "ndim": a.ndim} for a in abi.args],
        "numeric_profile": abi.numeric_profile,
        "precision_rules": list(abi.precision_rules),
        "shapes": [{"shape_id": r["shape_id"], "dims": r["values"]} for r in shapes],
        "hardware": {"arch": "gfx936", "compute_units": 80, "wavefront": 64, "lds_bytes": 65536, "agpr": False},
        "helpers": _GEN_HLK_HELPERS_DOC,
    }


def materialize_generated_c0(
    *,
    required_symbol: str,
    response: Mapping[str, Any],
) -> tuple[HIPRegimeVariant, str]:
    src = str(response.get("hip_source") or "")
    if not src.strip():
        raise ValueError("generated candidate_0 requires non-empty hip_source")
    sym = str(response.get("symbol") or required_symbol).strip() or required_symbol
    bx = int(response.get("block_x") or 64)
    by = int(response.get("block_y") or 1)
    bz = int(response.get("block_z") or 1)
    if bx <= 0 or by <= 0 or bz <= 0 or (bx * by * bz) > 1024:
        raise ValueError(f"invalid block dims ({bx}, {by}, {bz}); product must be in [1, 1024]")
    gx = str(response.get("grid_x_expr") or "1").strip() or "1"
    gy = str(response.get("grid_y_expr") or "1").strip() or "1"
    gz = str(response.get("grid_z_expr") or "1").strip() or "1"
    sh = str(response.get("shared_bytes_expr") or "0").strip() or "0"
    launch = HIPLaunchSpec(symbol=sym, block=(bx, by, bz), grid_expr=(gx, gy, gz), shared_bytes_expr=sh)
    var = HIPRegimeVariant(
        regime_id="__default__",
        hip_source=src,
        launch_spec=launch,
        primitive_id="generated_c0_from_scratch",
        parent_regime_source="from_scratch",
        round_index=0,
    )
    return var, src


# ---------------------------------------------------------------------------
# Candidate construction & Gate 0-3 evaluation interface (mockable for tests)
# ---------------------------------------------------------------------------

def materialize_candidate_variant(
    *,
    task_key: str,
    regime_id: str,
    round_idx: int,
    attempt_tag: str,
    response: Mapping[str, Any],
    parent_bundle_id: str,
    parent_variant: HIPRegimeVariant | None = None,
    enable_extended_catalog: bool = False,
    catalog_seed: int | None = None,
) -> tuple[HIPRegimeVariant, dict[str, Any], str]:
    """Turn a Coder/Debugger/SingleAgent JSON response into a `HIPRegimeVariant`."""
    action = str(response["action"])
    sym = f"sk_{regime_id[:10]}_r{round_idx}_{attempt_tag}"
    if action == "instantiate_skeleton":
        raw_knobs = response.get("knobs_json") or "{}"
        knobs = json.loads(raw_knobs) if isinstance(raw_knobs, str) else dict(raw_knobs)
        if not isinstance(knobs, dict):
            raise ValueError("knobs_json must decode to a JSON object")
        gk = instantiate_skeleton(task_key, sym, knobs, extended_catalog=enable_extended_catalog, catalog_seed=catalog_seed)
        var = HIPRegimeVariant(
            regime_id=regime_id,
            hip_source=gk.hip_source,
            launch_spec=gk.launch_spec,
            primitive_id=gk.primitive_id,
            parent_regime_source=parent_bundle_id,
            round_index=round_idx,
        )
        return var, dict(gk.knobs), gk.hip_source

    if action == "slot_patch":
        if parent_variant is None:
            raise ValueError("slot_patch requires an existing promoted parent_variant")
        slot_id = str(response.get("slot_id") or "").strip()
        replacement = str(response.get("replacement_code") or "")
        patched_src = apply_slot_patch(parent_variant.hip_source, slot_id, replacement)
        code_sha = _sha256_bytes(replacement.encode("utf-8"))[:12]
        var = HIPRegimeVariant(
            regime_id=regime_id,
            hip_source=patched_src,
            launch_spec=parent_variant.launch_spec,
            primitive_id=f"{parent_variant.primitive_id}+slot:{slot_id}",
            parent_regime_source=parent_bundle_id,
            round_index=round_idx,
        )
        return var, {"slot_patch": True, "slot_id": slot_id, "code_sha12": code_sha}, patched_src

    custom_sym = str(response.get("symbol") or sym).strip() or sym
    src = str(response.get("hip_source") or "")
    gx = str(response.get("grid_x") or "1").strip() or "1"
    gy = str(response.get("grid_y") or "1").strip() or "1"
    gz = str(response.get("grid_z") or "1").strip() or "1"
    bx = int(response.get("block_x") or 64)
    if not src.strip():
        raise ValueError("custom_hip_patch requires non-empty hip_source")
    launch = HIPLaunchSpec(symbol=custom_sym, block=(bx, 1, 1), grid_expr=(gx, gy, gz), shared_bytes_expr="0")
    var = HIPRegimeVariant(
        regime_id=regime_id,
        hip_source=src,
        launch_spec=launch,
        primitive_id="custom_hip_patch",
        parent_regime_source=parent_bundle_id,
        round_index=round_idx,
    )
    return var, {"custom_hip": True, "block_x": bx, "grid_x": gx}, src


@dataclass
class GateOutcome:
    passed: bool
    failed_stage: str = ""
    diagnostic: str = ""
    numeric_precision_hint: str = ""
    isa: dict[str, Any] | None = None
    pmc: dict[str, Any] | None = None
    kept: bool = False
    statuses: dict[str, str] = field(default_factory=dict)
    min_speedups_vs_g0: dict[str, float] = field(default_factory=dict)
    regime_geomean_vs_g0: float | None = None
    parent_statuses: dict[str, str] = field(default_factory=dict)
    min_speedups_vs_parent: dict[str, float] = field(default_factory=dict)
    regime_geomean_vs_parent: float | None = None
    conflict_signal: dict[str, Any] | None = None
    aa_noise_d: float | None = None
    aa_stable: bool = True
    shape_max_rel_iqr: dict[str, float] = field(default_factory=dict)
    reconfirmed: bool = False
    new_bundle_id: str | None = None


class EvaluationEngine(Protocol):
    def evaluate_baseline(self, portfolio: MultiShapePortfolio, out_dir: Path) -> tuple[str, dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        ...

    def evaluate_candidate(
        self,
        *,
        task_key: str,
        regime_id: str,
        rows: Sequence[Mapping[str, Any]],
        portfolio: MultiShapePortfolio,
        g0_bundle_id: str,
        parent_bundle_id: str,
        variant: HIPRegimeVariant,
        work_dir: Path,
        collect_pmc: bool,
    ) -> GateOutcome:
        ...

    def evaluate_final(
        self,
        *,
        task_key: str,
        g0_bundle_id: str,
        portfolio: MultiShapePortfolio,
        out_dir: Path,
    ) -> dict[str, Any]:
        ...

    def validate_generated_c0(
        self,
        *,
        task_key: str,
        rows: Sequence[Mapping[str, Any]],
        variant: HIPRegimeVariant,
        work_dir: Path,
    ) -> GateOutcome:
        ...


class LiveBW1000EvaluationEngine:
    """Real BW1000 Gate 0 -> 1 -> 2 -> 3 engine using DTK hipcc, official runner, and hipprof."""

    def __init__(
        self,
        *,
        task_key: str,
        selected_card: dict[str, Any],
        bound_env: dict[str, str],
        shape_spec: str,
        cpu_affinity: list[int],
        holdout_spec: str | Path = "configs/paired_agent_holdout_v1.json",
    ) -> None:
        self.task_key = task_key
        self.selected_card = selected_card
        self.bound_env = bound_env
        self.shape_spec = shape_spec
        self.holdout_spec = str(holdout_spec)
        self.cpu_affinity = cpu_affinity
        self.abi = build_task_abi_contract(task_key, shape_spec=shape_spec)
        self.store = CandidateStore(STORE)
        self.compiler = DTKHipccBackend()
        self.adapter = get_task_adapter(task_key)
        self.task = self.adapter.task
        _, policy = self.adapter.load_contract("all", shape_spec=shape_spec)
        self.atol = float(policy["tolerance"]["atol"])
        self.rtol = float(policy["tolerance"]["rtol"])
        self.is_matmul = task_key in ("matmul_v1", "matmul_bias_silu_v1")
        self.evaluator = LiveBW1000EvaluatorBackend(
            task_key=task_key,
            selected_card=selected_card,
            env=bound_env,
            shape_spec=shape_spec,
            cpu_affinity=cpu_affinity,
        )

    def _make_cases(self, dims: Sequence[int]) -> list[tuple[str, tuple]]:
        import torch

        base_row = {ax: int(v) for ax, v in zip(self.abi.axes, dims)}
        cases: list[tuple[str, tuple]] = []
        for pat, seed in (("uniform", 2026), ("uniform", 2027), ("zeros", 0), ("tail_probe", 0)):
            inp = tuple(t.to("cuda") for t in self.task.reference.make_inputs({**base_row, "pattern": pat, "seed": seed}))
            cases.append((f"{pat}-s{seed}", inp))
        if self.task_key == "reduce_sum_v1":
            m, n = int(dims[0]), int(dims[1])
            cancel = torch.zeros((m, n), dtype=torch.float16, device="cuda")
            if n >= 3:
                cancel[:, 0] = 2048.0
                cancel[:, 1] = -2048.0
                cancel[:, -1] = 0.5
            cases.append(("cancel_tail", (cancel,)))
        elif self.task_key == "matmul_bias_silu_v1":
            inp59 = tuple(t.to("cuda") for t in self.task.reference.make_inputs({**base_row, "pattern": "uniform", "seed": 59007}))
            cases.append(("uniform-s59007", inp59))
            cases.append(("uniform-s59007-negA", (-inp59[0].clone(), inp59[1].clone(), inp59[2].clone())))
        return cases

    def register_portfolio(self, portfolio: MultiShapePortfolio) -> str:
        """Persist an updated MultiShapePortfolio and return its CandidateStore bundle ID."""
        return register_portfolio_bundle(self.store, portfolio, shape_spec=self.shape_spec).id

    def evaluate_baseline(
        self,
        portfolio: MultiShapePortfolio,
        out_dir: Path,
    ) -> tuple[str, dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        g0_bundle = register_portfolio_bundle(self.store, portfolio, shape_spec=self.shape_spec)
        rep, _ = self.evaluator.run_evaluate_cli(g0_bundle.id, out_dir / "g0-eval", check_only=False)
        if rep.get("status") != "provisional_pass":
            raise RuntimeError(f"G0 baseline eval failed: {rep.get('status')}")
        metrics = _extract_timing_metrics(rep)
        grouped = partition_task_shapes(
            self.task_key,
            task_shapes(self.task_key, spec=load_shape_spec(self.shape_spec)),
            custom_splits=portfolio.custom_splits,
            regime_mode=portfolio.regime_mode,
        )
        pmc_map: dict[str, dict[str, Any]] = {}
        for rid, rows in grouped.items():
            anchor = str(rows[0]["shape_id"])
            try:
                p = self.evaluator.collect_triple_pmc(g0_bundle.id, anchor, out_dir / "g0-pmc" / rid)
                if p:
                    pmc_map[rid] = p
            except Exception:
                pass
        return g0_bundle.id, metrics, pmc_map

    def evaluate_candidate(
        self,
        *,
        task_key: str,
        regime_id: str,
        rows: Sequence[Mapping[str, Any]],
        portfolio: MultiShapePortfolio,
        g0_bundle_id: str,
        parent_bundle_id: str,
        variant: HIPRegimeVariant,
        work_dir: Path,
        collect_pmc: bool,
    ) -> GateOutcome:
        import torch

        del task_key
        # Gate 0: static preflight (v7 wrapper exempts launch_bounds/block-thread constants)
        gate0 = preflight_hip_variant_v7(self.abi, variant, rows)
        if not gate0.passed:
            return GateOutcome(passed=False, failed_stage="gate0_preflight", diagnostic=json.dumps(gate0.errors, ensure_ascii=False))

        out_dtype = getattr(torch, self.task.output_dtype)
        isa_summary: dict[str, Any] | None = None
        for row in rows:
            sid = str(row["shape_id"])
            dims = [int(v) for v in row["values"]]
            key = "x".join(map(str, dims))
            resolved = variant.launch_spec.resolve_for_dims(self.abi.axes, dims, len(self.abi.args))
            full_src = self.abi.render_abi_preamble(dims, variant.launch_spec.symbol) + "\n" + variant.hip_source
            # Gate 1: compile on gfx936
            try:
                art = self.compiler.compile_code_object(
                    full_src,
                    work_dir / "compile",
                    f"{variant.launch_spec.symbol}_{key}",
                    emit_assembly=(isa_summary is None),
                )
            except Exception as exc:
                return GateOutcome(passed=False, failed_stage="gate1_compile", diagnostic=str(exc)[-1200:])

            if isa_summary is None and art.asm_text:
                bt = resolved["block"][0] * resolved["block"][1] * resolved["block"][2]
                isa_summary = analyze_gfx936_assembly(
                    art.asm_text,
                    block_threads=bt,
                    dynamic_lds_bytes=resolved["shared"],
                    is_matmul=self.is_matmul,
                )

            # Gate 2: multi-pattern correctness + rounding witnesses
            cases = self._make_cases(dims)
            io_stub = [[list(t.shape), str(t.dtype).split(".")[-1]] for t in cases[0][1]] + [
                [list(self.task.output_shape(cases[0][1])), self.task.output_dtype]
            ]
            graph = {
                "binaries": [base64.b64encode(art.elf_bytes).decode("ascii")],
                "calls": [{
                    "binary": 0,
                    "symbol": resolved["symbol"],
                    "args": resolved["args"],
                    "grid": resolved["grid"],
                    "block": resolved["block"],
                    "shared": resolved["shared"],
                }],
                "workspace": resolved["workspace"],
            }
            checked_graph(graph, len(io_stub))
            lg = LaunchGraph(graph, io_stub)
            fn, _ = prepare_launch_or_fallback(lg)
            for cname, inp in cases:
                exp = self.task.reference.reference(*inp)
                out = torch.full(self.task.output_shape(inp), float("nan"), dtype=out_dtype, device="cuda")
                fn(*inp, out)
                torch.cuda.synchronize()
                if not bool(torch.isfinite(out).all()):
                    return GateOutcome(
                        passed=False,
                        failed_stage="gate2_correctness",
                        diagnostic=f"{sid}/{cname}: nonfinite_output",
                        numeric_precision_hint=f"{sid}/{cname}: nonfinite",
                        isa=isa_summary,
                    )
                delta = (out - exp).abs()
                bad = int((delta > self.atol + self.rtol * exp.abs()).sum().item())
                me = float(delta.max().item())
                if bad > 0:
                    hint = f"{sid}/{cname}: bad={bad} max_err={me:.6g} (tol atol={self.atol}, rtol={self.rtol})"
                    return GateOutcome(
                        passed=False,
                        failed_stage="gate2_correctness",
                        diagnostic=hint,
                        numeric_precision_hint=hint,
                        isa=isa_summary,
                    )

        # Gate 3: same-card 2 A/A + 3 A/B paired confirmation (dual-baseline: vs parent when regime already promoted, else vs g0/c0)
        cand_portfolio = portfolio.with_variant(variant)
        cand_bundle = register_portfolio_bundle(self.store, cand_portfolio, shape_spec=self.shape_spec)
        sids = [str(r["shape_id"]) for r in rows]
        has_parent = (parent_bundle_id != g0_bundle_id) and (regime_id in portfolio.variants)
        anchor_bundle_id = parent_bundle_id if has_parent else g0_bundle_id
        runs = self.evaluator.compare_five_windows(
            anchor_bundle_id,
            cand_bundle.id,
            sids,
            work_dir / ("confirm-parent" if has_parent else "confirm"),
        )
        assess = assess_windows(runs, sids)
        aa_noise_d = round(max((float(g["noise"]) for g in assess["gates"]), default=0.0), 4)
        aa_stable = all(bool(g["stable"]) for g in assess["gates"])
        shape_max_rel_iqr = {
            sid: round(max((float(x) for x in assess["shapes"][sid]["relative_iqrs"]), default=0.0), 4)
            for sid in sids
        }
        statuses = {sid: assess["shapes"][sid]["status"] for sid in sids}
        min_sp = {sid: round(min(assess["shapes"][sid]["speedups"]), 4) for sid in sids}
        g_min = round(_geomean(list(min_sp.values())) or 1.0, 4)
        gain_shapes = [sid for sid, st in statuses.items() if st == "gain"]
        loss_shapes = [sid for sid, st in statuses.items() if st == "loss"]
        reconfirmed = False
        unstable_shapes = [sid for sid, st in statuses.items() if st == "unstable"]
        should_reconfirm = (
            not loss_shapes
            and bool(unstable_shapes)
            and (
                (not gain_shapes and max(min_sp.values(), default=0.0) >= 1.15)
                or (min(min_sp.values(), default=0.0) >= 1.25)
            )
        )
        if should_reconfirm:
            reconfirmed = True
            runs = self.evaluator.compare_five_windows(
                anchor_bundle_id,
                cand_bundle.id,
                sids,
                work_dir / ("confirm-parent-retry" if has_parent else "confirm-retry"),
                invalidate_aa_cache=True,
            )
            assess = assess_windows(runs, sids)
            aa_noise_d = round(max((float(g["noise"]) for g in assess["gates"]), default=0.0), 4)
            aa_stable = all(bool(g["stable"]) for g in assess["gates"])
            shape_max_rel_iqr = {
                sid: round(max((float(x) for x in assess["shapes"][sid]["relative_iqrs"]), default=0.0), 4)
                for sid in sids
            }
            statuses = {sid: assess["shapes"][sid]["status"] for sid in sids}
            min_sp = {sid: round(min(assess["shapes"][sid]["speedups"]), 4) for sid in sids}
            g_min = round(_geomean(list(min_sp.values())) or 1.0, 4)
            gain_shapes = [sid for sid, st in statuses.items() if st == "gain"]
            loss_shapes = [sid for sid, st in statuses.items() if st == "loss"]
            unstable_shapes = [sid for sid, st in statuses.items() if st == "unstable"]
        conflict_signal: dict[str, Any] | None = None
        shape_dims: dict[str, dict[str, int]] = {}
        for r in rows:
            sid_r = str(r["shape_id"])
            vals_r = [int(v) for v in r["values"]]
            d_map = {str(ax): vals_r[i] for i, ax in enumerate(self.abi.axes) if i < len(vals_r)}
            prod = 1
            for v in vals_r:
                prod *= v
            d_map["NUMEL"] = prod
            shape_dims[sid_r] = d_map
        if gain_shapes and loss_shapes:
            conflict_signal = {
                "conflict_kind": "pareto_loss",
                "baseline": "parent" if has_parent else "g0",
                "gain_shapes": gain_shapes,
                "loss_shapes": loss_shapes,
                "min_speedups": min_sp,
                "shape_max_rel_iqr": shape_max_rel_iqr,
                "shape_dims": shape_dims,
                "recommendation": "split_regime",
            }
        elif gain_shapes and unstable_shapes and (not loss_shapes) and len(rows) >= 2:
            conflict_signal = {
                "conflict_kind": "outlier_unstable",
                "baseline": "parent" if has_parent else "g0",
                "gain_shapes": gain_shapes,
                "loss_shapes": [],
                "outlier_shapes": unstable_shapes,
                "min_speedups": min_sp,
                "shape_max_rel_iqr": shape_max_rel_iqr,
                "shape_dims": shape_dims,
                "recommendation": "split_regime_isolate_outliers",
            }
        keep = (not loss_shapes) and bool(gain_shapes)

        pmc_out = None
        if collect_pmc:
            try:
                pmc_out = self.evaluator.collect_triple_pmc(cand_bundle.id, sids[0], work_dir / "pmc")
            except Exception:
                pmc_out = None

        return GateOutcome(
            passed=True,
            kept=keep,
            isa=isa_summary,
            pmc=pmc_out,
            statuses=statuses,
            min_speedups_vs_g0={} if has_parent else min_sp,
            regime_geomean_vs_g0=None if has_parent else g_min,
            parent_statuses=statuses if has_parent else {},
            min_speedups_vs_parent=min_sp if has_parent else {},
            regime_geomean_vs_parent=g_min if has_parent else None,
            conflict_signal=conflict_signal,
            aa_noise_d=aa_noise_d,
            aa_stable=aa_stable,
            shape_max_rel_iqr=shape_max_rel_iqr,
            reconfirmed=reconfirmed,
            new_bundle_id=cand_bundle.id,
        )

    def validate_generated_c0(
        self,
        *,
        task_key: str,
        rows: Sequence[Mapping[str, Any]],
        variant: HIPRegimeVariant,
        work_dir: Path,
    ) -> GateOutcome:
        """Validate Round-0 Agent-generated `candidate_0` across ALL shapes (Gate 0 -> 1 -> 2)."""
        import torch

        del task_key
        gate0 = preflight_hip_variant_v7(self.abi, variant, rows)
        if not gate0.passed:
            return GateOutcome(passed=False, failed_stage="gate0_preflight", diagnostic=json.dumps(gate0.errors, ensure_ascii=False))

        out_dtype = getattr(torch, self.task.output_dtype)
        isa_summary: dict[str, Any] | None = None
        for row in rows:
            sid = str(row["shape_id"])
            dims = [int(v) for v in row["values"]]
            key = "x".join(map(str, dims))
            resolved = variant.launch_spec.resolve_for_dims(self.abi.axes, dims, len(self.abi.args))
            full_src = self.abi.render_abi_preamble(dims, variant.launch_spec.symbol) + "\n" + variant.hip_source
            try:
                art = self.compiler.compile_code_object(
                    full_src,
                    work_dir / "compile",
                    f"{variant.launch_spec.symbol}_{key}",
                    emit_assembly=(isa_summary is None),
                )
            except Exception as exc:
                return GateOutcome(passed=False, failed_stage="gate1_compile", diagnostic=f"{sid}: {str(exc)[-1200:]}")

            if isa_summary is None and art.asm_text:
                bt = resolved["block"][0] * resolved["block"][1] * resolved["block"][2]
                isa_summary = analyze_gfx936_assembly(
                    art.asm_text,
                    block_threads=bt,
                    dynamic_lds_bytes=resolved["shared"],
                    is_matmul=self.is_matmul,
                )

            cases = self._make_cases(dims)
            io_stub = [[list(t.shape), str(t.dtype).split(".")[-1]] for t in cases[0][1]] + [
                [list(self.task.output_shape(cases[0][1])), self.task.output_dtype]
            ]
            graph = {
                "binaries": [base64.b64encode(art.elf_bytes).decode("ascii")],
                "calls": [{
                    "binary": 0,
                    "symbol": resolved["symbol"],
                    "args": resolved["args"],
                    "grid": resolved["grid"],
                    "block": resolved["block"],
                    "shared": resolved["shared"],
                }],
                "workspace": resolved["workspace"],
            }
            checked_graph(graph, len(io_stub))
            lg = LaunchGraph(graph, io_stub)
            fn, _ = prepare_launch_or_fallback(lg)
            for cname, inp in cases:
                exp = self.task.reference.reference(*inp)
                out = torch.full(self.task.output_shape(inp), float("nan"), dtype=out_dtype, device="cuda")
                try:
                    fn(*inp, out)
                    torch.cuda.synchronize()
                except Exception as exc:
                    return GateOutcome(
                        passed=False,
                        failed_stage="gate2_correctness",
                        diagnostic=f"{sid}/{cname}: runtime error: {str(exc)[-800:]}",
                        isa=isa_summary,
                    )
                if not bool(torch.isfinite(out).all()):
                    return GateOutcome(
                        passed=False,
                        failed_stage="gate2_correctness",
                        diagnostic=f"{sid}/{cname}: nonfinite_output",
                        numeric_precision_hint=f"{sid}/{cname}: nonfinite",
                        isa=isa_summary,
                    )
                delta = (out - exp).abs()
                bad = int((delta > self.atol + self.rtol * exp.abs()).sum().item())
                me = float(delta.max().item())
                if bad > 0:
                    hint = f"{sid}/{cname}: bad={bad} max_err={me:.6g} (tol atol={self.atol}, rtol={self.rtol})"
                    return GateOutcome(
                        passed=False,
                        failed_stage="gate2_correctness",
                        diagnostic=hint,
                        numeric_precision_hint=hint,
                        isa=isa_summary,
                    )
        return GateOutcome(passed=True, kept=True, isa=isa_summary)

    def evaluate_final(
        self,
        *,
        task_key: str,
        g0_bundle_id: str,
        portfolio: MultiShapePortfolio,
        out_dir: Path,
    ) -> dict[str, Any]:
        final_bundle = register_portfolio_bundle(self.store, portfolio, shape_spec=self.shape_spec)
        rep, _ = self.evaluator.run_evaluate_cli(final_bundle.id, out_dir / "final-eval", check_only=False)
        metrics = _extract_timing_metrics(rep) if rep.get("status") == "provisional_pass" else {}

        holdout: dict[str, Any] = {}
        h_path = Path(self.holdout_spec)
        if h_path.is_file():
            h_spec = load_shape_spec(h_path)
            if task_key in {r["task_key"] for r in h_spec["tasks"]}:
                h_eval = LiveBW1000EvaluatorBackend(
                    task_key=task_key,
                    selected_card=self.selected_card,
                    env=self.bound_env,
                    shape_spec=str(h_path),
                    cpu_affinity=self.cpu_affinity,
                )
                if portfolio.g0_candidate_id == "generated_c0_from_scratch" and "__default__" in portfolio.variants:
                    h_base_p = initialize_portfolio_from_generated_hip(
                        task_key,
                        self.abi,
                        portfolio.variants["__default__"],
                        shape_spec=str(h_path),
                        regime_mode=portfolio.regime_mode,
                    )
                    h_g0 = register_portfolio_bundle(self.store, h_base_p, shape_spec=str(h_path))
                    h_opt_p = h_base_p
                else:
                    h_g0 = register_portfolio_bundle(
                        self.store,
                        initialize_portfolio_from_frozen_g0(task_key, shape_spec=str(h_path)),
                        shape_spec=str(h_path),
                    )
                    h_opt_p = initialize_portfolio_from_frozen_g0(task_key, shape_spec=str(h_path))
                for rid, var in portfolio.variants.items():
                    h_opt_p = h_opt_p.with_variant(var, extra_splits=portfolio.custom_splits)
                h_opt = register_portfolio_bundle(self.store, h_opt_p, shape_spec=str(h_path))
                hg0, _ = h_eval.run_evaluate_cli(h_g0.id, out_dir / "holdout-g0", check_only=False)
                hopt, _ = h_eval.run_evaluate_cli(h_opt.id, out_dir / "holdout-opt", check_only=False)
                holdout = {
                    "g0_status": hg0.get("status"),
                    "opt_status": hopt.get("status"),
                    "g0_metrics": _extract_timing_metrics(hg0) if hg0.get("status") == "provisional_pass" else {},
                    "opt_metrics": _extract_timing_metrics(hopt) if hopt.get("status") == "provisional_pass" else {},
                }
        return {
            "g0_bundle_id": g0_bundle_id,
            "final_bundle_id": final_bundle.id,
            "final_eval_status": rep.get("status"),
            "final_metrics": metrics,
            "holdout": holdout,
        }


# ---------------------------------------------------------------------------
# Campaign runner & 4-arm ablation driver
# ---------------------------------------------------------------------------

def evaluate_stagnation_triggers(
    regime_state: Mapping[str, Mapping[str, Any]],
    grouped: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[str]]:
    """Return per-regime real stagnation reasons (never low roofline alone)."""
    triggers: dict[str, list[str]] = {}
    for rid in grouped:
        st = regime_state.get(rid) or {}
        reasons: list[str] = []
        if st.get("flat_stagnation_signal") or int(st.get("consecutive_all_flat", 0)) >= 2:
            reasons.append("consecutive_all_flat>=2")
        if int(st.get("consecutive_failures", 0)) >= 2:
            reasons.append("consecutive_failures>=2")
        sigs = st.get("error_signatures") or []
        counts: dict[tuple[str, str], int] = {}
        for sig in sigs:
            key = (str(sig.get("stage") or ""), str(sig.get("kind") or ""))
            counts[key] = counts.get(key, 0) + 1
        if any(v >= 2 for v in counts.values()):
            reasons.append("repeated_error_signature>=2")
        if reasons:
            triggers[rid] = reasons
    return triggers


def check_external_budget(
    ledger: Mapping[str, Any],
    *,
    elapsed_s: float,
    max_llm_calls: int | None = None,
    max_total_tokens: int | None = None,
    max_wall_s: float | None = None,
) -> str | None:
    """Return stop reason string when any strict external budget cap is reached."""
    if max_llm_calls is not None and int(ledger.get("total_requests", 0)) >= int(max_llm_calls):
        return f"max_llm_calls:{ledger.get('total_requests')}/{max_llm_calls}"
    total_tok = int(ledger.get("prompt_tokens", 0)) + int(ledger.get("completion_tokens", 0))
    if max_total_tokens is not None and total_tok >= int(max_total_tokens):
        return f"max_total_tokens:{total_tok}/{max_total_tokens}"
    if max_wall_s is not None and float(elapsed_s) >= float(max_wall_s):
        return f"max_wall_s:{elapsed_s:.1f}/{max_wall_s}"
    return None


def run_skeleton_campaign(
    *,
    task_key: str,
    arm: str,
    rounds: int,
    max_repairs: int,
    out_dir: Path,
    transport: LLMTransport,
    engine: EvaluationEngine,
    shape_spec: str = "configs/thesis_dev_v2_shapes.json",
    shared_baseline: tuple[str, dict[str, dict[str, Any]], dict[str, dict[str, Any]]] | None = None,
    device_info: Mapping[str, Any] | None = None,
    max_tokens: int = 4096,
    allow_custom_splits: bool = False,
    enable_patch_refine: bool = False,
    enable_slot_patch: bool = False,
    from_scratch: bool = False,
    gen_max_repairs: int = 3,
    max_custom_splits: int = 1,
    gen_max_tokens: int = 8192,
    cooldown_failures: int = 2,
    regime_mode: str = "prior",
    holdout_spec: str | Path | None = None,
    core_slot_fail_cap: int = 2,
    epilogue_slot_fail_cap: int = 1,
    seed: int | None = None,
    temperature: float | None = None,
    skill_memory_path: str | Path | None = None,
    skill_memory_mode: str = "off",
    enable_extended_catalog: bool = False,
    catalog_seed: int | None = None,
    fair_single_agent: bool = False,
    max_llm_calls: int | None = None,
    max_total_tokens: int | None = None,
    max_wall_s: float | None = None,
) -> dict[str, Any]:
    """Execute one auditable `(task, arm)` multi-shape campaign."""
    if arm not in ABLATION_ARMS:
        raise ValueError(f"unsupported arm {arm!r}; choose from {ABLATION_ARMS}")
    if task_key not in SKELETON_CATALOG:
        raise ValueError(f"no gfx936 skeleton registered for {task_key!r}")
    if regime_mode not in ("prior", "single"):
        raise ValueError(f"unsupported regime_mode {regime_mode!r}; expected 'prior' or 'single'")
    if catalog_seed is not None:
        if type(catalog_seed) is not int or enable_extended_catalog:
            raise ValueError("capability catalog seed must be an integer and use its own track")
        if not from_scratch or skill_memory_mode != "off":
            raise ValueError("capability catalog requires an independent from-scratch run with memory off")
    if skill_memory_mode not in ("off", "always", "on_stagnation"):
        raise ValueError("skill_memory_mode must be one of off, always, on_stagnation")

    if regime_mode == "single":
        allow_custom_splits = True
        max_custom_splits = max(int(max_custom_splits), 3)

    out_dir.mkdir(parents=True, exist_ok=True)
    loaded = load_shape_spec(shape_spec)
    shapes = task_shapes(task_key, spec=loaded)
    regime_cfg = load_hip_regime_config()
    active_splits: list[dict[str, Any]] = []
    grouped = partition_task_shapes(task_key, shapes, config=regime_cfg, regime_mode=regime_mode)
    adaptive_rounds = rounds <= 0
    if adaptive_rounds:
        rounds = 6 if regime_mode == "single" else compute_adaptive_rounds(len(grouped))

    if from_scratch:
        sys_ver = "hip_skeleton_agent_v6_unified"
    elif enable_slot_patch:
        sys_ver = "hip_skeleton_agent_v5"
    elif allow_custom_splits or enable_patch_refine or seed is not None:
        sys_ver = "hip_skeleton_agent_v4"
    else:
        sys_ver = "hip_skeleton_agent_v3"
    plan: dict[str, Any] = {
        "schema_version": 1,
        "system": sys_ver,
        "task_key": task_key,
        "arm": arm,
        "rounds": rounds,
        "adaptive_rounds": adaptive_rounds,
        "cooldown_failures": int(cooldown_failures),
        "regime_mode": regime_mode,
        "holdout_spec": str(holdout_spec) if holdout_spec is not None else "configs/paired_agent_holdout_v1.json",
        "skill_memory_path": str(skill_memory_path) if skill_memory_path else "",
        "skill_memory_mode": skill_memory_mode,
        "skill_memory_sha256": None,
        "core_slot_fail_cap": int(core_slot_fail_cap),
        "epilogue_slot_fail_cap": int(epilogue_slot_fail_cap),
        "max_repairs": max_repairs,
        "shape_spec": shape_spec,
        "device_index": (device_info or {}).get("runtime_index"),
        "device_pci": (device_info or {}).get("pci_bus_id"),
        "cpu_affinity": list((device_info or {}).get("cpu_affinity") or ()),
        "card_numa_node": (device_info or {}).get("card_numa_node"),
        "cpu_affinity_local_numa": (device_info or {}).get("cpu_affinity_local_numa"),
        "formal_performance_eligible": False,
        "fair_single_agent": bool(fair_single_agent),
        "max_llm_calls": max_llm_calls,
        "max_total_tokens": max_total_tokens,
        "max_wall_s": max_wall_s,
        "capability_catalog_seed": catalog_seed,
        "catalog_track": ("composable" if catalog_seed is not None else
                          "B_extended" if enable_extended_catalog else "A_fair_v7"),
        "enable_extended_catalog": bool(enable_extended_catalog),
    }
    if from_scratch:
        plan["from_scratch"] = True
        plan["gen_max_repairs"] = int(gen_max_repairs)
    if allow_custom_splits:
        plan["allow_custom_splits"] = True
        plan["max_custom_splits"] = int(max_custom_splits)
    if enable_patch_refine:
        plan["enable_patch_refine"] = True
    if enable_slot_patch:
        plan["enable_slot_patch"] = True
    if seed is not None:
        plan["seed"] = int(seed)
    if temperature is not None:
        plan["temperature"] = float(temperature)
    _write_json(out_dir / "campaign_plan.json", plan)
    skill_memory = load_skill_memory(skill_memory_path, task_key) if skill_memory_mode != "off" else []
    if skill_memory_path:
        try:
            plan["skill_memory_sha256"] = hashlib.sha256(Path(skill_memory_path).read_bytes()).hexdigest()
            _write_json(out_dir / "campaign_plan.json", plan)
        except OSError:
            raise

    ledger = {
        "total_requests": 0,
        "gen_coder_requests": 0,
        "gen_debugger_requests": 0,
        "gen_attempts": 0,
        "judge_requests": 0,
        "coder_requests": 0,
        "debugger_requests": 0,
        "single_agent_requests": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "skeleton_attempts": 0,
        "slot_patch_attempts": 0,
        "slot_patch_promoted": 0,
        "core_slot_attempts": 0,
        "core_slot_promoted": 0,
        "epilogue_slot_attempts": 0,
        "epilogue_slot_promoted": 0,
        "custom_hip_attempts": 0,
        "custom_hip_promoted": 0,
        "custom_splits_applied": 0,
        "gate0_failures": 0,
        "slot_locked_rejections": 0,
        "gate1_failures": 0,
        "gate2_failures": 0,
        "gate3_promoted": 0,
        "gate3_rejected": 0,
        "gate3_reconfirm_retries": 0,
        "jitter_spared_retries": 0,
        "pareto_conflicts": 0,
        "cooldown_redirects": 0,
        "truncated_responses": 0,
    }
    campaign_start_monotonic = time.monotonic()

    def _charge(role: str, res: LLMCallResult) -> None:
        ledger["total_requests"] += 1
        ledger[f"{role}_requests"] += 1
        ledger["prompt_tokens"] += res.prompt_tokens
        ledger["completion_tokens"] += res.completion_tokens

    gen_record: dict[str, Any] | None = None
    judge_truncation_skips = 0
    c0_isa: dict[str, Any] | None = None
    if from_scratch:
        abi = build_task_abi_contract(task_key, shape_spec=shape_spec)
        req_sym = f"{task_key}_c0_hip"
        r0_dir = out_dir / "round-0"
        r0_dir.mkdir(parents=True, exist_ok=True)
        gen_payload = build_gen_coder_payload(task_key=task_key, required_symbol=req_sym, abi=abi, shapes=shapes)
        gen_attempts_log: list[dict[str, Any]] = []
        gen_error_sigs: list[dict[str, Any]] = []
        c0_variant: HIPRegimeVariant | None = None
        last_gen_err: dict[str, Any] | None = None
        g_res = transport.invoke(
            role="gen_coder",
            system_prompt=_role_prompt("gen_coder", SYSTEM_GEN_CODER, catalog_seed),
            user_payload=gen_payload,
            schema=GEN_CODER_SCHEMA,
            receipt_dir=r0_dir / "gen-coder",
            max_tokens=gen_max_tokens,
        )
        _charge("gen_coder", g_res)
        g_resp = g_res.parsed

        for g_idx in range(1 + max(0, int(gen_max_repairs))):
            ledger["gen_attempts"] += 1
            gtag = "g0" if g_idx == 0 else f"gd{g_idx}"
            try:
                cand_c0, cand_src = materialize_generated_c0(required_symbol=req_sym, response=g_resp)
                g_out = engine.validate_generated_c0(
                    task_key=task_key,
                    rows=shapes,
                    variant=cand_c0,
                    work_dir=r0_dir / gtag,
                )
            except Exception as exc:
                cand_c0 = None
                cand_src = str(g_resp.get("hip_source") or "")
                g_out = GateOutcome(passed=False, failed_stage="gate0_materialize", diagnostic=str(exc))

            gen_attempts_log.append({
                "tag": gtag,
                "passed": g_out.passed,
                "failed_stage": g_out.failed_stage,
                "diagnostic": g_out.diagnostic[:400],
                "isa": _sanitize_isa(g_out.isa),
            })
            if g_out.passed and cand_c0 is not None:
                c0_variant = cand_c0
                c0_isa = g_out.isa
                break
            if g_out.failed_stage in ("gate0_materialize", "gate0_preflight"):
                ledger["gate0_failures"] += 1
            elif g_out.failed_stage == "gate1_compile":
                ledger["gate1_failures"] += 1
            else:
                ledger["gate2_failures"] += 1
            err_sig = extract_error_signature(g_out.failed_stage, g_out.diagnostic)
            gen_error_sigs.append(err_sig)
            gen_escalation = build_repeated_error_escalation(gen_error_sigs, err_sig)
            res_fb = build_structured_resource_feedback(g_out.isa, pmc=None)
            last_gen_err = {
                "failed_stage": g_out.failed_stage,
                "failure_diagnostic": g_out.diagnostic[:1800],
                "failing_hip_source": cand_src[:4200],
                "error_signature": err_sig,
                "resource_feedback": res_fb,
            }
            if gen_escalation:
                last_gen_err["repeated_error_escalation"] = gen_escalation
            if g_idx < int(gen_max_repairs):
                try:
                    gd_res = transport.invoke(
                        role="gen_debugger",
                        system_prompt=_role_prompt("gen_debugger", SYSTEM_GEN_DEBUGGER, catalog_seed),
                        user_payload={**gen_payload, **last_gen_err},
                        schema=GEN_DEBUGGER_SCHEMA,
                        receipt_dir=r0_dir / f"gen-debugger-{g_idx + 1}",
                        max_tokens=gen_max_tokens,
                    )
                except ValueError as exc:
                    # A truncated debugger response is a recoverable generation
                    # failure. Keep the Round-0 receipt and let the next loop
                    # iteration (or the final failure path) write trajectory.json.
                    if "model_output_truncated" not in str(exc):
                        raise
                    ledger["truncated_responses"] += 1
                    gen_attempts_log.append({
                        "tag": f"gen-debugger-{g_idx + 1}",
                        "passed": False,
                        "failed_stage": "gen_debugger",
                        "diagnostic": str(exc)[:400],
                        "isa": {},
                    })
                    g_resp = {}
                    continue
                _charge("gen_debugger", gd_res)
                g_resp = gd_res.parsed

        gen_record = {
            "status": "passed" if c0_variant is not None else "failed",
            "attempts": gen_attempts_log,
            "passed_attempt": len(gen_attempts_log) if c0_variant is not None else None,
            "symbol": c0_variant.launch_spec.symbol if c0_variant is not None else None,
        }
        if c0_variant is None:
            fail_traj = {
                "plan": plan,
                "portfolio": None,
                "g0_bundle_id": None,
                "generation": gen_record,
                "final_eval": {"final_eval_status": "generation_failed", "final_metrics": {}, "holdout": {}},
                "summary": {
                    "baseline_origin": "generated_c0_from_scratch",
                    "gen_status": "failed",
                    "pass_1_5x_g0": 0,
                    "pass_1_5x_opt": 0,
                    "geomean_vs_g0": 1.0,
                    "geomean_g0_vs_pytorch": 0.0,
                    "geomean_opt_vs_pytorch": 0.0,
                    "promoted_regimes": [],
                },
                "cost_ledger": ledger,
                "rounds": [],
            }
            _write_json(out_dir / "trajectory.json", fail_traj)
            return fail_traj
        portfolio = initialize_portfolio_from_generated_hip(
            task_key, abi, c0_variant, shape_spec=shape_spec, regime_mode=regime_mode
        )
    else:
        portfolio = initialize_portfolio_from_frozen_g0(task_key, shape_spec=shape_spec)
        if regime_mode != "prior":
            portfolio = MultiShapePortfolio(
                task_key=portfolio.task_key,
                task_hash=portfolio.task_hash,
                shape_spec_version=portfolio.shape_spec_version,
                g0_candidate_id=portfolio.g0_candidate_id,
                g0_source_py=portfolio.g0_source_py,
                abi=portfolio.abi,
                variants=dict(portfolio.variants),
                custom_splits=portfolio.custom_splits,
                regime_mode=regime_mode,
            )

    if shared_baseline is not None and not from_scratch:
        g0_bundle_id, g0_metrics, g0_pmc = shared_baseline
    else:
        g0_bundle_id, g0_metrics, g0_pmc = engine.evaluate_baseline(portfolio, out_dir / "round-0")

    regime_state: dict[str, dict[str, Any]] = {}
    for rid, rows in grouped.items():
        sids = [str(r["shape_id"]) for r in rows]
        regime_state[rid] = {
            "promoted_count": 0,
            "consecutive_failures": 0,
            "skeleton_attempts": 0,
            "slot_failures": {},
            "jitter_strikes": 0,
            "conflict_signal": None,
            "consecutive_all_flat": 0,
            "flat_stagnation_signal": None,
            "current_knobs": None,
            "tried_knobs": [],
            "shape_timings": {sid: g0_metrics.get(sid, {}) for sid in sids},
            "shape_min_vs_g0": {sid: 1.0 for sid in sids},
            "isa": c0_isa,
            "pmc": g0_pmc.get(rid),
            "best_geo_vs_g0": 1.0,
        }

    history: list[dict[str, Any]] = []
    round_records: list[dict[str, Any]] = []
    parent_bundle_id = g0_bundle_id

    r_idx = 0
    budget_stop_reason: str | None = None
    while r_idx < rounds:
        budget_stop_reason = check_external_budget(
            ledger,
            elapsed_s=time.monotonic() - campaign_start_monotonic,
            max_llm_calls=max_llm_calls,
            max_total_tokens=max_total_tokens,
            max_wall_s=max_wall_s,
        )
        if budget_stop_reason:
            break
        r_idx += 1
        rdir = out_dir / f"round-{r_idx}"
        rdir.mkdir(parents=True, exist_ok=True)
        rec: dict[str, Any] = {"round": r_idx, "attempts": []}

        round_skill_memory: list[dict[str, Any]] = []
        if arm == "full_isa_pmc" and skill_memory:
            if skill_memory_mode == "always":
                round_skill_memory = [dict(v) for v in skill_memory]
            elif skill_memory_mode == "on_stagnation":
                stag_triggers = evaluate_stagnation_triggers(regime_state, grouped)
                if stag_triggers:
                    rec["stagnation_triggers"] = stag_triggers
                    round_skill_memory = [dict(skill_memory[0])]
        if round_skill_memory:
            rec["skill_memory_injected"] = [str(v.get("id") or "") for v in round_skill_memory]

        # If every active regime has hit cooldown, reset counters so remaining budget is usable
        if cooldown_failures > 0 and all(
            int(regime_state[k].get("consecutive_failures", 0)) >= cooldown_failures for k in grouped
        ):
            for k in grouped:
                regime_state[k]["consecutive_failures"] = 0

        if arm == "single_agent":
            payload = build_judge_payload(
                arm="full_isa_pmc",
                task_key=task_key,
                round_idx=r_idx,
                max_rounds=rounds,
                grouped_shapes=grouped,
                regime_state=regime_state,
                history=history,
                cooldown_failures=cooldown_failures,
                enable_extended_catalog=enable_extended_catalog,
                catalog_seed=catalog_seed,
            )
            sa_res = transport.invoke(
                role="single_agent",
                system_prompt=_role_prompt("single_agent", SYSTEM_SINGLE, catalog_seed),
                user_payload=payload,
                schema=SINGLE_AGENT_SCHEMA,
                receipt_dir=rdir / "single_agent",
                max_tokens=max_tokens,
            )
            _charge("single_agent", sa_res)
            sa = sa_res.parsed
            if sa.get("stop_early"):
                rec["stopped_early"] = True
                round_records.append(rec)
                break
            rid = str(sa["target_regime_id"])
            if rid not in grouped:
                rid = next(iter(grouped))
            rec["regime_id"] = rid
            resp = sa
        else:
            j_payload = build_judge_payload(
                arm=arm,
                task_key=task_key,
                round_idx=r_idx,
                max_rounds=rounds,
                grouped_shapes=grouped,
                regime_state=regime_state,
                history=history,
                cooldown_failures=cooldown_failures,
                enable_extended_catalog=enable_extended_catalog,
                catalog_seed=catalog_seed,
            )
            if arm == "full_isa_pmc" and round_skill_memory:
                j_payload["verified_skill_hints"] = [dict(v) for v in round_skill_memory]
            if enable_slot_patch:
                for rv in j_payload.get("regimes", []):
                    rrid = rv.get("regime_id")
                    pvar = portfolio.variants.get(rrid) if rrid else None
                    if pvar is not None and rrid in regime_state:
                        unlocked = _unlocked_slot_ids_for_regime(
                            task_key,
                            pvar.hip_source,
                            regime_state[rrid],
                            core_slot_fail_cap=core_slot_fail_cap,
                            epilogue_slot_fail_cap=epilogue_slot_fail_cap,
                        )
                        slots = describe_slots_for_source(pvar.hip_source, allowed_slot_ids=unlocked)
                        rv["editable_slots"] = slots
            if enable_slot_patch and allow_custom_splits:
                j_sys, j_schema = SYSTEM_JUDGE_SLOT_SPLIT, JUDGE_SLOT_SPLIT_SCHEMA
            elif enable_slot_patch:
                j_sys, j_schema = SYSTEM_JUDGE_SLOT, JUDGE_SLOT_SCHEMA
            elif allow_custom_splits:
                j_sys, j_schema = SYSTEM_JUDGE_SPLIT, JUDGE_SPLIT_SCHEMA
            else:
                j_sys, j_schema = SYSTEM_JUDGE, JUDGE_SCHEMA
            try:
                j_res = transport.invoke(
                    role="judge",
                    system_prompt=_role_prompt("judge", j_sys, catalog_seed),
                    user_payload=j_payload,
                    schema=j_schema,
                    receipt_dir=rdir / "judge",
                    max_tokens=max_tokens,
                )
                _charge("judge", j_res)
                j_dec = j_res.parsed
            except ValueError as exc:
                if "model_output_truncated" not in str(exc) or judge_truncation_skips >= 2:
                    raise
                judge_truncation_skips += 1
                rid_fallback = _pick_non_cooled_regime(grouped, regime_state, list(grouped))
                j_dec = {
                    "target_regime_id": rid_fallback,
                    "hypothesis": "deterministic fallback after truncated judge response",
                    "preferred_action": "instantiate_skeleton",
                    "target_knobs_json": "{}",
                    "stop_early": False,
                }
                if "split_rule_json" in j_schema.get("properties", {}):
                    j_dec["split_rule_json"] = ""
                rec["judge_truncation_fallback"] = {"skip": judge_truncation_skips, "error": str(exc)[:400]}
            rec["judge"] = j_dec
            if j_dec.get("stop_early"):
                rec["stopped_early"] = True
                round_records.append(rec)
                break
            if allow_custom_splits and len(active_splits) < int(max_custom_splits) and str(j_dec.get("split_rule_json") or "").strip():
                try:
                    raw_sp = json.loads(str(j_dec["split_rule_json"]))
                    sp = validate_custom_split(raw_sp)
                    trial_splits = [*active_splits, sp]
                    trial_grouped = partition_task_shapes(
                        task_key,
                        shapes,
                        custom_splits=trial_splits,
                        config=regime_cfg,
                        regime_mode=regime_mode,
                    )
                    pr = sp["parent_regime"]
                    cr = sp["child_regime"]
                    if pr in grouped and len(trial_grouped.get(pr, ())) >= 1 and len(trial_grouped.get(cr, ())) >= 1:
                        active_splits = trial_splits
                        grouped = trial_grouped
                        ledger["custom_splits_applied"] += 1
                        # Update parent & seed child regime states cleanly (inherit promoted parent variant when present)
                        p_old = regime_state[pr]
                        p_sids = {str(r["shape_id"]) for r in grouped[pr]}
                        c_sids = {str(r["shape_id"]) for r in grouped[cr]}
                        old_min_map = dict(p_old.get("shape_min_vs_g0") or {})
                        p_min_map = {sid: float(old_min_map.get(sid, 1.0)) for sid in p_sids}
                        p_best_geo = (
                            round(_geomean(list(p_min_map.values())) or 1.0, 4)
                            if portfolio.variants.get(pr) is not None
                            else 1.0
                        )
                        regime_state[pr] = {
                            **p_old,
                            "consecutive_failures": 0,
                            "conflict_signal": None,
                            "shape_timings": {sid: p_old["shape_timings"].get(sid, g0_metrics.get(sid, {})) for sid in p_sids},
                            "shape_min_vs_g0": p_min_map,
                            "best_geo_vs_g0": p_best_geo,
                        }
                        pvar_inherit = portfolio.variants.get(pr)
                        if pvar_inherit is not None:
                            child_var = HIPRegimeVariant(
                                regime_id=cr,
                                hip_source=pvar_inherit.hip_source,
                                launch_spec=pvar_inherit.launch_spec,
                                primitive_id=pvar_inherit.primitive_id,
                                parent_regime_source=pvar_inherit.parent_regime_source,
                                round_index=pvar_inherit.round_index,
                            )
                            portfolio = portfolio.with_variant(child_var, extra_splits=active_splits)
                            reg_fn = getattr(engine, "register_portfolio", None)
                            if callable(reg_fn):
                                parent_bundle_id = reg_fn(portfolio)
                            child_timings = {sid: p_old["shape_timings"].get(sid, g0_metrics.get(sid, {})) for sid in c_sids}
                            child_min_vs_g0 = {sid: float(old_min_map.get(sid, 1.0)) for sid in c_sids}
                            child_best_geo = round(_geomean(list(child_min_vs_g0.values())) or 1.0, 4)
                            child_cur_knobs = p_old.get("current_knobs")
                        else:
                            portfolio = replace(portfolio, custom_splits=tuple(active_splits))
                            child_timings = {sid: g0_metrics.get(sid, {}) for sid in c_sids}
                            child_min_vs_g0 = {sid: 1.0 for sid in c_sids}
                            child_best_geo = 1.0
                            child_cur_knobs = None
                        regime_state[cr] = {
                            "promoted_count": 0,
                            "consecutive_failures": 0,
                            "skeleton_attempts": 0,
                            "slot_failures": {},
                            "jitter_strikes": 0,
                            "conflict_signal": None,
                            "current_knobs": child_cur_knobs,
                            "tried_knobs": [],
                            "shape_timings": child_timings,
                            "shape_min_vs_g0": child_min_vs_g0,
                            "isa": p_old.get("isa") if pvar_inherit is not None else c0_isa,
                            "pmc": p_old.get("pmc") if pvar_inherit is not None else g0_pmc.get(pr),
                            "best_geo_vs_g0": child_best_geo,
                        }
                        rec["split_applied"] = sp
                        if adaptive_rounds and rounds < 12:
                            rounds = min(12, rounds + 2)
                            plan["rounds"] = rounds
                            _write_json(out_dir / "campaign_plan.json", plan)
                except Exception as exc:
                    rec["split_rejected"] = str(exc)[:200]
            rid = str(j_dec["target_regime_id"])
            if rid not in grouped:
                rid = next(iter(grouped))
            # Enforce hard cooldown redirect when Judge still selects a cooled-down regime
            if cooldown_failures > 0:
                non_cooled = [
                    k for k in grouped
                    if int(regime_state[k].get("consecutive_failures", 0)) < cooldown_failures
                ]
                if non_cooled and rid not in non_cooled:
                    orig_rid = rid
                    rid = _pick_non_cooled_regime(grouped, regime_state, non_cooled)
                    rec["cooldown_redirect"] = {"requested": orig_rid, "selected": rid}
                    ledger["cooldown_redirects"] += 1
            rec["regime_id"] = rid

            cur_var = portfolio.variants.get(rid)
            unlocked_slots = (
                _unlocked_slot_ids_for_regime(
                    task_key,
                    cur_var.hip_source,
                    regime_state[rid],
                    core_slot_fail_cap=core_slot_fail_cap,
                    epilogue_slot_fail_cap=epilogue_slot_fail_cap,
                )
                if (enable_slot_patch and cur_var is not None)
                else set()
            )
            use_slot = bool(enable_slot_patch and cur_var is not None and unlocked_slots)
            use_patch = bool(
                not use_slot
                and enable_patch_refine
                and cur_var is not None
                and regime_state[rid]["promoted_count"] >= 1
            )
            c_payload = build_coder_payload(
                task_key=task_key,
                regime_id=rid,
                shapes=grouped[rid],
                judge_decision=j_dec,
                parent_knobs=regime_state[rid]["current_knobs"],
                enable_patch_refine=use_patch,
                enable_slot_patch=use_slot,
                parent_hip_source=cur_var.hip_source if (use_slot or use_patch) else None,
                parent_primitive_id=cur_var.primitive_id if (use_slot or use_patch) else None,
                allowed_slot_ids=unlocked_slots if use_slot else None,
                recent_isa_diff=(regime_state[rid].get("last_isa_diff") if arm == "full_isa_pmc" else None),
                verified_skill_hints=(round_skill_memory if arm == "full_isa_pmc" else None),
                enable_extended_catalog=enable_extended_catalog,
                catalog_seed=catalog_seed,
            )
            c_sys = SYSTEM_CODER_SLOT if use_slot else (SYSTEM_CODER_PATCH if use_patch else SYSTEM_CODER)
            c_schema = CODER_SLOT_SCHEMA if use_slot else CODER_SCHEMA
            c_res = transport.invoke(
                role="coder",
                system_prompt=_role_prompt("coder", c_sys, catalog_seed),
                user_payload=c_payload,
                schema=c_schema,
                receipt_dir=rdir / "coder",
                max_tokens=max_tokens,
            )
            _charge("coder", c_res)
            resp = c_res.parsed

        rows = grouped[rid]
        promoted = False
        final_outcome = "failed"
        last_knobs: dict[str, Any] | None = None
        last_hint = ""
        last_geo: float | None = None
        last_geo_parent: float | None = None
        last_isa_diff: dict[str, Any] | None = None

        max_tries = 1 if (arm == "single_agent" and not fair_single_agent) else (1 + max_repairs)
        cur_parent_var = portfolio.variants.get(rid)
        round_unlocked_slots = (
            _unlocked_slot_ids_for_regime(
                task_key,
                cur_parent_var.hip_source,
                regime_state[rid],
                core_slot_fail_cap=core_slot_fail_cap,
                epilogue_slot_fail_cap=epilogue_slot_fail_cap,
            )
            if (enable_slot_patch and cur_parent_var is not None)
            else set()
        )
        parent_slots = (
            describe_slots_for_source(cur_parent_var.hip_source, allowed_slot_ids=round_unlocked_slots)
            if (enable_slot_patch and cur_parent_var is not None)
            else []
        )
        spared_this_round = False
        conflict_this_round = False
        last_slot_id_tried = ""
        last_slot_locked = False
        for attempt_idx in range(max_tries):
            tag = "a0" if attempt_idx == 0 else f"d{attempt_idx}"
            act = resp.get("action")
            req_slot_id = str(resp.get("slot_id") or "").strip() if act == "slot_patch" else ""
            slot_tier = ""

            # Hard Gate 0 enforcement for locked/disallowed @SLOT targets before counting/compilation
            if act == "slot_patch" and (not enable_slot_patch or req_slot_id not in round_unlocked_slots):
                ledger["gate0_failures"] += 1
                ledger["slot_locked_rejections"] += 1
                last_slot_locked = True
                diag_msg = (
                    f"Slot {req_slot_id!r} is locked or unavailable for regime {rid!r}; "
                    f"unlocked_slots={sorted(round_unlocked_slots)}. "
                    "Choose an unlocked core slot or switch to action='instantiate_skeleton'."
                )
                att = {"tag": tag, "action": act, "passed": False, "failed_stage": "gate0_slot_locked", "diagnostic": diag_msg}
                rec["attempts"].append(att)
                last_hint = diag_msg[:300]
                if (arm != "single_agent" or fair_single_agent) and attempt_idx + 1 < max_tries:
                    is_slot_err = bool(parent_slots)
                    repair_role = "single_agent" if arm == "single_agent" else "debugger"
                    repair_dir = rdir / (f"single-repair-{attempt_idx + 1}" if arm == "single_agent" else f"debugger-{attempt_idx + 1}")
                    d_payload = build_debugger_payload(
                        task_key=task_key,
                        regime_id=rid,
                        shapes=rows,
                        failed_stage="gate0_slot_locked",
                        failure_diagnostic=diag_msg,
                        failing_action=str(act),
                        failing_knobs=None,
                        failing_hip_source="",
                        failing_slot_id=req_slot_id,
                        failing_replacement_code=str(resp.get("replacement_code") or ""),
                        editable_slots=parent_slots if is_slot_err else None,
                        enable_extended_catalog=enable_extended_catalog,
                        catalog_seed=catalog_seed,
                    )
                    d_res = transport.invoke(
                        role=repair_role,
                        system_prompt=_role_prompt("debugger", SYSTEM_DEBUGGER_SLOT if is_slot_err else SYSTEM_DEBUGGER, catalog_seed),
                        user_payload=d_payload,
                        schema=DEBUGGER_SLOT_SCHEMA if is_slot_err else DEBUGGER_SCHEMA,
                        receipt_dir=repair_dir,
                        max_tokens=max_tokens,
                    )
                    _charge(repair_role, d_res)
                    resp = d_res.parsed
                    continue
                break

            last_slot_locked = False
            last_slot_id_tried = req_slot_id
            if act == "instantiate_skeleton":
                ledger["skeleton_attempts"] += 1
            elif act == "slot_patch":
                ledger["slot_patch_attempts"] += 1
                if cur_parent_var is not None and req_slot_id:
                    all_p_slots = extract_slots(cur_parent_var.hip_source)
                    slot_tier = str((all_p_slots.get(req_slot_id) or {}).get("tier", "epilogue"))
                    if slot_tier == "core":
                        ledger["core_slot_attempts"] += 1
                    else:
                        ledger["epilogue_slot_attempts"] += 1
            else:
                ledger["custom_hip_attempts"] += 1

            try:
                var, knobs, hip_src = materialize_candidate_variant(
                    task_key=task_key,
                    regime_id=rid,
                    round_idx=r_idx,
                    attempt_tag=tag,
                    response=resp,
                    parent_bundle_id=parent_bundle_id,
                    parent_variant=cur_parent_var,
                    enable_extended_catalog=enable_extended_catalog,
                    catalog_seed=catalog_seed,
                )
            except Exception as exc:
                ledger["gate0_failures"] += 1
                att = {"tag": tag, "action": act, "passed": False, "failed_stage": "gate0_materialize", "diagnostic": str(exc)}
                err_sig = extract_error_signature("gate0_materialize", str(exc))
                r_sigs = regime_state[rid].setdefault("error_signatures", [])
                r_sigs.append(err_sig)
                att["error_signature"] = err_sig
                escalation = build_repeated_error_escalation(r_sigs, err_sig)
                if escalation:
                    att["repeated_error_escalation"] = escalation
                rec["attempts"].append(att)
                last_hint = str(exc)[:300]
                if (arm != "single_agent" or fair_single_agent) and attempt_idx + 1 < max_tries:
                    is_slot_err = act == "slot_patch" and bool(parent_slots)
                    repair_role = "single_agent" if arm == "single_agent" else "debugger"
                    repair_dir = rdir / (f"single-repair-{attempt_idx + 1}" if arm == "single_agent" else f"debugger-{attempt_idx + 1}")
                    d_payload = build_debugger_payload(
                        task_key=task_key,
                        regime_id=rid,
                        shapes=rows,
                        failed_stage="gate0_materialize",
                        failure_diagnostic=str(exc),
                        failing_action=str(act),
                        failing_knobs=None,
                        failing_hip_source=str(resp.get("hip_source") or ""),
                        failing_slot_id=str(resp.get("slot_id") or "") if is_slot_err else "",
                        failing_replacement_code=str(resp.get("replacement_code") or "") if is_slot_err else "",
                        editable_slots=parent_slots if is_slot_err else None,
                        enable_extended_catalog=enable_extended_catalog,
                        catalog_seed=catalog_seed,
                        repeated_error_escalation=escalation,
                    )
                    d_res = transport.invoke(
                        role=repair_role,
                        system_prompt=_role_prompt("debugger", SYSTEM_DEBUGGER_SLOT if is_slot_err else SYSTEM_DEBUGGER, catalog_seed),
                        user_payload=d_payload,
                        schema=DEBUGGER_SLOT_SCHEMA if is_slot_err else DEBUGGER_SCHEMA,
                        receipt_dir=repair_dir,
                        max_tokens=max_tokens,
                    )
                    _charge(repair_role, d_res)
                    resp = d_res.parsed
                    continue
                break

            last_knobs = knobs
            knobs_newly_added = knobs not in regime_state[rid]["tried_knobs"]
            if knobs_newly_added:
                regime_state[rid]["tried_knobs"].append(knobs)
            out = engine.evaluate_candidate(
                task_key=task_key,
                regime_id=rid,
                rows=rows,
                portfolio=portfolio,
                g0_bundle_id=g0_bundle_id,
                parent_bundle_id=parent_bundle_id,
                variant=var,
                work_dir=rdir / tag,
                collect_pmc=(arm == "full_isa_pmc"),
            )
            if out.passed:
                statuses_now = out.statuses or {}
                if statuses_now and all(st == "flat" for st in statuses_now.values()):
                    regime_state[rid]["consecutive_all_flat"] = int(
                        regime_state[rid].get("consecutive_all_flat", 0)
                    ) + 1
                    if regime_state[rid]["consecutive_all_flat"] >= 2:
                        regime_state[rid]["flat_stagnation_signal"] = {
                            "consecutive_all_flat": regime_state[rid]["consecutive_all_flat"],
                            "recommendation": "switch_algorithm_axis_or_core_slot",
                        }
                else:
                    regime_state[rid]["consecutive_all_flat"] = 0
                    regime_state[rid]["flat_stagnation_signal"] = None
            # Compute effective vs_g0 (direct on first promotion, or chained via parent on subsequent rounds)
            prev_min_vs_g0 = dict(regime_state[rid].get("shape_min_vs_g0") or {})
            eff_min_vs_g0 = dict(out.min_speedups_vs_g0 or {})
            eff_geo_vs_g0 = out.regime_geomean_vs_g0
            if out.min_speedups_vs_parent and not eff_min_vs_g0:
                eff_min_vs_g0 = {
                    sid: round(float(prev_min_vs_g0.get(sid, 1.0)) * float(sp_p), 4)
                    for sid, sp_p in out.min_speedups_vs_parent.items()
                }
                eff_geo_vs_g0 = round(_geomean(list(eff_min_vs_g0.values())) or 1.0, 4)

            att = {
                "tag": tag,
                "action": resp.get("action"),
                "knobs": knobs,
                "passed": out.passed,
                "failed_stage": out.failed_stage,
                "diagnostic": out.diagnostic[:400],
                "kept": out.kept,
                "statuses": out.statuses,
                "min_speedups_vs_g0": eff_min_vs_g0,
                "regime_geomean_vs_g0": eff_geo_vs_g0,
                "parent_statuses": out.parent_statuses,
                "min_speedups_vs_parent": out.min_speedups_vs_parent,
                "regime_geomean_vs_parent": out.regime_geomean_vs_parent,
                "conflict_signal": out.conflict_signal,
                "aa_noise_d": out.aa_noise_d,
                "aa_stable": out.aa_stable,
                "shape_max_rel_iqr": out.shape_max_rel_iqr,
                "isa": _sanitize_isa(out.isa),
            }
            rec["attempts"].append(att)

            if not out.passed:
                if out.failed_stage == "gate0_preflight":
                    ledger["gate0_failures"] += 1
                elif out.failed_stage == "gate1_compile":
                    ledger["gate1_failures"] += 1
                elif out.failed_stage == "gate2_correctness":
                    ledger["gate2_failures"] += 1
                last_hint = out.numeric_precision_hint or out.diagnostic[:300]
                err_sig = extract_error_signature(out.failed_stage, out.diagnostic)
                r_sigs = regime_state[rid].setdefault("error_signatures", [])
                r_sigs.append(err_sig)
                att["error_signature"] = err_sig
                escalation = build_repeated_error_escalation(r_sigs, err_sig)
                if escalation:
                    att["repeated_error_escalation"] = escalation
                if (arm != "single_agent" or fair_single_agent) and attempt_idx + 1 < max_tries:
                    is_slot_err = act == "slot_patch" and bool(parent_slots)
                    repair_role = "single_agent" if arm == "single_agent" else "debugger"
                    repair_dir = rdir / (f"single-repair-{attempt_idx + 1}" if arm == "single_agent" else f"debugger-{attempt_idx + 1}")
                    d_payload = build_debugger_payload(
                        task_key=task_key,
                        regime_id=rid,
                        shapes=rows,
                        failed_stage=out.failed_stage,
                        failure_diagnostic=out.diagnostic,
                        failing_action=str(act),
                        failing_knobs=knobs,
                        failing_hip_source=hip_src,
                        failing_slot_id=str(resp.get("slot_id") or "") if is_slot_err else "",
                        failing_replacement_code=str(resp.get("replacement_code") or "") if is_slot_err else "",
                        editable_slots=parent_slots if is_slot_err else None,
                        enable_extended_catalog=enable_extended_catalog,
                        catalog_seed=catalog_seed,
                        repeated_error_escalation=escalation,
                        resource_feedback=build_structured_resource_feedback(out.isa, out.pmc),
                    )
                    d_res = transport.invoke(
                        role=repair_role,
                        system_prompt=_role_prompt("debugger", SYSTEM_DEBUGGER_SLOT if is_slot_err else SYSTEM_DEBUGGER, catalog_seed),
                        user_payload=d_payload,
                        schema=DEBUGGER_SLOT_SCHEMA if is_slot_err else DEBUGGER_SCHEMA,
                        receipt_dir=repair_dir,
                        max_tokens=max_tokens,
                    )
                    _charge(repair_role, d_res)
                    resp = d_res.parsed
                    continue
                break

            if arm == "full_isa_pmc":
                last_isa_diff = build_parent_candidate_diff(
                    regime_state[rid].get("isa"), out.isa,
                    regime_state[rid].get("pmc"), out.pmc,
                )
                att["isa_diff"] = last_isa_diff
                regime_state[rid]["last_isa_diff"] = last_isa_diff

            last_geo = eff_geo_vs_g0
            last_geo_parent = out.regime_geomean_vs_parent
            if act == "instantiate_skeleton":
                regime_state[rid]["skeleton_attempts"] = int(regime_state[rid].get("skeleton_attempts", 0)) + 1
            if out.reconfirmed:
                ledger["gate3_reconfirm_retries"] += 1
            if out.conflict_signal:
                ledger["pareto_conflicts"] += 1
                regime_state[rid]["conflict_signal"] = out.conflict_signal

            # Dual-baseline Gate 3 promotion:
            # - If parent comparison ran, require out.kept (zero loss vs parent & >=1 gain vs parent) AND geo_vs_parent > 1.005
            # - Else (first promotion vs g0/c0), require out.kept AND geo_vs_g0 > best_geo_vs_g0 * 1.005
            if out.min_speedups_vs_parent:
                can_promote = bool(
                    out.kept
                    and (out.regime_geomean_vs_parent or 0.0) > 1.005
                    and (eff_geo_vs_g0 or 0.0) > regime_state[rid]["best_geo_vs_g0"] * 1.005
                )
            else:
                can_promote = bool(
                    out.kept
                    and (eff_geo_vs_g0 or 0.0) > regime_state[rid]["best_geo_vs_g0"] * 1.005
                )

            if can_promote:
                portfolio = portfolio.with_variant(var, extra_splits=active_splits)
                if act == "slot_patch":
                    ledger["slot_patch_promoted"] += 1
                    if slot_tier == "core":
                        ledger["core_slot_promoted"] += 1
                    else:
                        ledger["epilogue_slot_promoted"] += 1
                    if req_slot_id:
                        regime_state[rid].setdefault("slot_failures", {})[req_slot_id] = 0
                elif act == "instantiate_skeleton":
                    # Promoting a new skeleton changes the editable loop body -> reset slot locks
                    regime_state[rid]["slot_failures"] = {}
                elif act == "custom_hip_patch":
                    ledger["custom_hip_promoted"] += 1
                if out.new_bundle_id:
                    parent_bundle_id = out.new_bundle_id
                regime_state[rid]["promoted_count"] += 1
                regime_state[rid]["consecutive_failures"] = 0
                regime_state[rid]["consecutive_all_flat"] = 0
                regime_state[rid]["flat_stagnation_signal"] = None
                regime_state[rid]["error_signatures"] = []
                regime_state[rid]["jitter_strikes"] = 0
                regime_state[rid]["conflict_signal"] = None
                regime_state[rid]["current_knobs"] = knobs
                regime_state[rid]["best_geo_vs_g0"] = eff_geo_vs_g0 or 1.0
                if out.isa:
                    regime_state[rid]["isa"] = out.isa
                if out.pmc:
                    regime_state[rid]["pmc"] = out.pmc
                for sid, sp in eff_min_vs_g0.items():
                    base_m = dict(regime_state[rid]["shape_timings"].get(sid) or {})
                    base_m["min_speedup_vs_g0"] = sp
                    if base_m.get("vs_pytorch_speedup"):
                        base_m["est_vs_pytorch"] = round(float(base_m["vs_pytorch_speedup"]) * float(sp), 4)
                    if sid in out.min_speedups_vs_parent:
                        base_m["last_speedup_vs_parent"] = out.min_speedups_vs_parent[sid]
                    regime_state[rid]["shape_timings"][sid] = base_m
                    regime_state[rid]["shape_min_vs_g0"][sid] = sp
                ledger["gate3_promoted"] += 1
                promoted = True
                final_outcome = "promoted"
            else:
                ledger["gate3_rejected"] += 1
                if out.conflict_signal:
                    conflict_this_round = True
                    final_outcome = "reject_pareto_conflict"
                else:
                    is_high_gain_jitter = bool(
                        out.reconfirmed
                        and not any(st == "loss" for st in (out.statuses or {}).values())
                        and any(st == "unstable" for st in (out.statuses or {}).values())
                        and (
                            (
                                regime_state[rid]["promoted_count"] == 0
                                and max((eff_min_vs_g0 or {}).values(), default=0.0) >= 1.50
                            )
                            or (
                                min(
                                    (out.min_speedups_vs_parent or eff_min_vs_g0 or {}).values(),
                                    default=0.0,
                                )
                                >= 1.25
                            )
                        )
                    )
                    if is_high_gain_jitter and int(regime_state[rid].get("jitter_strikes", 0)) == 0:
                        regime_state[rid]["jitter_strikes"] = 1
                        ledger["jitter_spared_retries"] += 1
                        spared_this_round = True
                        if knobs_newly_added and knobs in regime_state[rid]["tried_knobs"]:
                            regime_state[rid]["tried_knobs"].remove(knobs)
                        final_outcome = "reject_jitter_spared"
                    else:
                        if is_high_gain_jitter:
                            regime_state[rid]["jitter_strikes"] = int(regime_state[rid].get("jitter_strikes", 0)) + 1
                        final_outcome = "reject_no_gain"
            break

        if not promoted and not spared_this_round and not conflict_this_round:
            regime_state[rid]["consecutive_failures"] = int(regime_state[rid].get("consecutive_failures", 0)) + 1
            if resp.get("action") == "slot_patch" and last_slot_id_tried and not last_slot_locked:
                sf_map = regime_state[rid].setdefault("slot_failures", {})
                sf_map[last_slot_id_tried] = int(sf_map.get(last_slot_id_tried, 0)) + 1

        history.append(
            {
                "round": r_idx,
                "regime_id": rid,
                "action": resp.get("action"),
                "knobs": last_knobs,
                "outcome": final_outcome,
                "regime_geomean_vs_g0": last_geo,
                "regime_geomean_vs_parent": last_geo_parent,
                "numeric_precision_hint": last_hint,
                "isa_diff": last_isa_diff,
            }
        )
        round_records.append(rec)

    final_eval = engine.evaluate_final(
        task_key=task_key,
        g0_bundle_id=g0_bundle_id,
        portfolio=portfolio,
        out_dir=out_dir / "final",
    )
    final_metrics = final_eval.get("final_metrics") or {}
    vs_g0_list, vs_pt_g0_list, vs_pt_f_list = [], [], []
    pass_g0 = 0
    pass_opt = 0
    for row in shapes:
        sid = str(row["shape_id"])
        m0 = g0_metrics.get(sid) or {}
        mf = final_metrics.get(sid) or {}
        u0, uf = m0.get("g0_median_us"), mf.get("g0_median_us")
        sp0, spf = m0.get("vs_pytorch_speedup"), mf.get("vs_pytorch_speedup")
        if u0 and uf and uf > 0:
            vs_g0_list.append(u0 / uf)
        if sp0:
            vs_pt_g0_list.append(sp0)
            if sp0 >= 1.5:
                pass_g0 += 1
        if spf:
            vs_pt_f_list.append(spf)
            if spf >= 1.5:
                pass_opt += 1

    summary_dict: dict[str, Any] = {
        "baseline_origin": "generated_c0_from_scratch" if from_scratch else "frozen_g0",
        "pass_1_5x_g0": pass_g0,
        "pass_1_5x_opt": pass_opt,
        "geomean_vs_g0": round(_geomean(vs_g0_list) or 1.0, 4),
        "geomean_g0_vs_pytorch": round(_geomean(vs_pt_g0_list) or 1.0, 4),
        "geomean_opt_vs_pytorch": round(_geomean(vs_pt_f_list) or 1.0, 4),
        "promoted_regimes": sorted(k for k in portfolio.variants.keys() if k != "__default__"),
    }
    if budget_stop_reason:
        summary_dict["budget_stop_reason"] = budget_stop_reason
    if from_scratch and gen_record is not None:
        summary_dict["gen_status"] = gen_record["status"]
        summary_dict["gen_passed_attempt"] = gen_record["passed_attempt"]
        summary_dict["geomean_vs_c0"] = summary_dict["geomean_vs_g0"]
        summary_dict["geomean_c0_vs_pytorch"] = summary_dict["geomean_g0_vs_pytorch"]

    trajectory: dict[str, Any] = {
        "plan": plan,
        "portfolio": portfolio.to_summary_dict(),
        "g0_bundle_id": g0_bundle_id,
        "final_eval": final_eval,
        "summary": summary_dict,
        "cost_ledger": ledger,
        "rounds": round_records,
    }
    if gen_record is not None:
        trajectory["generation"] = gen_record
    _write_json(out_dir / "trajectory.json", trajectory)
    return trajectory


def run_ablation_suite(
    *,
    task_key: str,
    arms: Sequence[str],
    rounds: int,
    max_repairs: int,
    out_dir: Path,
    transport: LLMTransport,
    engine: EvaluationEngine,
    shape_spec: str = "configs/thesis_dev_v2_shapes.json",
    device_info: Mapping[str, Any] | None = None,
    max_tokens: int = 4096,
    allow_custom_splits: bool = False,
    enable_patch_refine: bool = False,
    enable_slot_patch: bool = False,
    cooldown_failures: int = 2,
    regime_mode: str = "prior",
    holdout_spec: str | Path | None = None,
    seed: int | None = None,
    temperature: float | None = None,
    enable_extended_catalog: bool = False,
    catalog_seed: int | None = None,
) -> dict[str, Any]:
    """Run equal-budget arms sequentially on the same physical PCI with shared Round-0 G0."""
    out_dir.mkdir(parents=True, exist_ok=True)
    init_p = replace(initialize_portfolio_from_frozen_g0(task_key, shape_spec=shape_spec), regime_mode=regime_mode)
    shared = engine.evaluate_baseline(init_p, out_dir / "shared-round-0")
    arm_summaries: dict[str, Any] = {}
    for arm in arms:
        print(f"=== [SKELETON ABLATE] task={task_key} arm={arm} rounds={rounds} ===", flush=True)
        traj = run_skeleton_campaign(
            task_key=task_key,
            arm=arm,
            rounds=rounds,
            max_repairs=max_repairs,
            out_dir=out_dir / arm,
            transport=transport,
            engine=engine,
            shape_spec=shape_spec,
            shared_baseline=shared,
            device_info=device_info,
            max_tokens=max_tokens,
            allow_custom_splits=allow_custom_splits,
            enable_patch_refine=enable_patch_refine,
            enable_slot_patch=enable_slot_patch,
            cooldown_failures=cooldown_failures,
            regime_mode=regime_mode,
            holdout_spec=holdout_spec,
            seed=seed,
            temperature=temperature,
            enable_extended_catalog=enable_extended_catalog,
            catalog_seed=catalog_seed,
        )
        arm_summaries[arm] = {
            "summary": traj["summary"],
            "cost_ledger": traj["cost_ledger"],
        }
    suite = {
        "schema_version": 1,
        "task_key": task_key,
        "device_index": (device_info or {}).get("runtime_index"),
        "device_pci": (device_info or {}).get("pci_bus_id"),
        "rounds": rounds,
        "max_repairs": max_repairs,
        "formal_performance_eligible": False,
        "arms": arm_summaries,
    }
    _write_json(out_dir / "ablation_suite.json", suite)
    return suite


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("run", "ablate"):
        p = sub.add_parser(name)
        p.add_argument("--task", required=True, choices=tuple(sorted(SKELETON_CATALOG)))
        p.add_argument("--card", type=int, required=True, help="Explicit idle card strictly in {4,5,6,7} (never 0-3).")
        p.add_argument("--cpu-affinity", default="auto", help="CPU list or auto for the card's NUMA-local CPU")
        p.add_argument("--model-url", default="http://127.0.0.1:8003/v1")
        p.add_argument("--model-name", default="Qwen3.8-Flash-Next")
        p.add_argument("--wire-api", default="chat", choices=("chat", "responses"))
        p.add_argument("--reasoning-effort", default="", choices=("", "low", "medium", "high"))
        p.add_argument("--api-key-env", default="OPENAI_API_KEY")
        p.add_argument("--extra-header", action="append", default=[], help="Extra HTTP header KEY=VALUE (not persisted to receipts).")
        p.add_argument("--rounds", type=int, default=4, help="Fixed rounds (>0) or 0 for adaptive regime-proportional budget.")
        p.add_argument("--cooldown-failures", type=int, default=2, help="Consecutive failures before cooling down a regime (0 disables).")
        p.add_argument("--max-repairs", type=int, default=1)
        p.add_argument("--max-tokens", type=int, default=4096)
        p.add_argument("--timeout-s", type=float, default=300.0)
        p.add_argument("--llm-retries", type=int, default=2)
        p.add_argument("--temperature", type=float, default=0.2)
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--allow-custom-splits", action="store_true")
        p.add_argument("--max-custom-splits", type=int, default=1)
        p.add_argument("--regime-mode", default="prior", choices=("prior", "single"))
        p.add_argument("--holdout-spec", default="configs/paired_agent_holdout_v1.json")
        p.add_argument("--enable-patch-refine", action="store_true")
        p.add_argument("--enable-slot-patch", action="store_true")
        p.add_argument("--from-scratch", action="store_true")
        p.add_argument("--gen-max-repairs", type=int, default=3)
        p.add_argument("--gen-max-tokens", type=int, default=8192)
        p.add_argument("--min-free-gib", type=int, default=40)
        p.add_argument("--max-busy", type=int, default=10)
        p.add_argument("--shape-spec", default="configs/thesis_dev_v2_shapes.json")
        p.add_argument("--skill-memory", default="", help="Optional read-only verified skill memory JSON")
        p.add_argument("--skill-memory-mode", default="off", choices=("off", "always", "on_stagnation"))
        p.add_argument("--capability-catalog-seed", type=int, help="Enable the default-free capability catalog with this ordering seed.")
        p.add_argument("--fair-single-agent", action="store_true", help="Grant single_agent equal self-repair allowance and feedback as multi-agent.")
        p.add_argument("--max-llm-calls", type=int, default=None)
        p.add_argument("--max-total-tokens", type=int, default=None)
        p.add_argument("--max-wall-s", type=float, default=None)
        p.add_argument("--enable-extended-catalog", action="store_true", help="Opt into Track B kmaj_f32_mmac catalog for matmul tasks.")
        p.add_argument("--out", required=True)
        if name == "run":
            p.add_argument("--arm", default="full_isa_pmc", choices=ABLATION_ARMS)
        else:
            p.add_argument("--arms", default=",".join(ABLATION_ARMS))
    args = parser.parse_args(argv)
    if args.capability_catalog_seed is not None:
        args.holdout_spec = ""

    validate_compute_card_selection(args.card)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    card, bound_env = admit_bw1000_compute_card(
        out_dir / "device-selection.json",
        preferred_card=args.card,
        min_free_gib=args.min_free_gib,
        max_busy=args.max_busy,
    )
    if card["runtime_index"] != args.card:
        raise RuntimeError(f"Requested card {args.card} unavailable; admitted {card['runtime_index']} instead.")

    numa_info = resolve_numa_local_cpu(int(card["runtime_index"]), str(card["pci_bus_id"]))
    if str(args.cpu_affinity).strip().lower() == "auto":
        cpu_affinity = [int(numa_info["cpu"])]
    else:
        cpu_affinity = [int(c) for c in str(args.cpu_affinity).split(",") if str(c).strip()]
    is_local = all(int(c) in [int(v) for v in numa_info["local_cpus"]] for c in cpu_affinity)
    if not is_local:
        print(f"[WARN] cross-NUMA cpu_affinity={cpu_affinity} local_cpus={numa_info['local_cpus']}", file=sys.stderr)
    card = dict(card)
    card["cpu_affinity"] = cpu_affinity
    card["card_numa_node"] = int(numa_info["numa_node"])
    card["cpu_affinity_local_numa"] = bool(is_local)

    import os
    os.environ["HIP_VISIBLE_DEVICES"] = str(card["runtime_index"])
    os.environ["HLK_DEVICE_INDEX"] = str(card["runtime_index"])
    os.environ["HLK_DEVICE_PCI"] = str(card["pci_bus_id"])
    os.environ["TILELANG_DISABLE_CACHE"] = "1"
    os.environ.pop("HLK_PREPARED_LAUNCH_BINDING", None)

    extra_headers: dict[str, str] = {}
    for item in args.extra_header:
        if "=" in item:
            k, v = item.split("=", 1)
            extra_headers[k.strip()] = v.strip()
    if args.wire_api == "responses":
        transport: LLMTransport = OpenAIResponsesTransport(
            base_url=args.model_url,
            model=args.model_name,
            reasoning_effort=args.reasoning_effort or "high",
            api_key_env=args.api_key_env,
            extra_headers=extra_headers,
            timeout_s=args.timeout_s,
            max_retries=args.llm_retries,
        )
    else:
        transport = OpenAICompatTransport(
            base_url=args.model_url,
            model=args.model_name,
            temperature=args.temperature,
            seed=args.seed,
            timeout_s=args.timeout_s,
            max_retries=args.llm_retries,
        )
    engine = LiveBW1000EvaluationEngine(
        task_key=args.task,
        selected_card=card,
        bound_env=bound_env,
        shape_spec=args.shape_spec,
        cpu_affinity=cpu_affinity,
        holdout_spec=args.holdout_spec,
    )
    if args.cmd == "run":
        traj = run_skeleton_campaign(
            task_key=args.task,
            arm=args.arm,
            rounds=args.rounds,
            max_repairs=args.max_repairs,
            out_dir=out_dir,
            transport=transport,
            engine=engine,
            shape_spec=args.shape_spec,
            device_info=card,
            max_tokens=args.max_tokens,
            allow_custom_splits=args.allow_custom_splits,
            max_custom_splits=args.max_custom_splits,
            enable_patch_refine=args.enable_patch_refine,
            enable_slot_patch=args.enable_slot_patch,
            from_scratch=args.from_scratch,
            gen_max_repairs=args.gen_max_repairs,
            gen_max_tokens=args.gen_max_tokens,
            cooldown_failures=args.cooldown_failures,
            regime_mode=args.regime_mode,
            holdout_spec=args.holdout_spec,
            seed=args.seed,
            temperature=args.temperature,
            skill_memory_path=args.skill_memory or None,
            skill_memory_mode=args.skill_memory_mode,
            enable_extended_catalog=args.enable_extended_catalog,
            catalog_seed=args.capability_catalog_seed,
            fair_single_agent=args.fair_single_agent,
            max_llm_calls=args.max_llm_calls,
            max_total_tokens=args.max_total_tokens,
            max_wall_s=args.max_wall_s,
        )
        print(json.dumps(traj["summary"], indent=2), flush=True)
    else:
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        suite = run_ablation_suite(
            task_key=args.task,
            arms=arms,
            rounds=args.rounds,
            max_repairs=args.max_repairs,
            out_dir=out_dir,
            transport=transport,
            engine=engine,
            shape_spec=args.shape_spec,
            device_info=card,
            max_tokens=args.max_tokens,
            allow_custom_splits=args.allow_custom_splits,
            enable_patch_refine=args.enable_patch_refine,
            enable_slot_patch=args.enable_slot_patch,
            cooldown_failures=args.cooldown_failures,
            regime_mode=args.regime_mode,
            holdout_spec=args.holdout_spec,
            seed=args.seed,
            temperature=args.temperature,
            enable_extended_catalog=args.enable_extended_catalog,
            catalog_seed=args.capability_catalog_seed,
            fair_single_agent=args.fair_single_agent,
            max_llm_calls=args.max_llm_calls,
            max_total_tokens=args.max_total_tokens,
            max_wall_s=args.max_wall_s,
        )
        print(json.dumps(suite["arms"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
