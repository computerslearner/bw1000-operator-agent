"""On-demand tri-role HIP optimization agents with strict 4-arm ablation isolation.

Combines CudaForge's curated metric Judge + lightweight Coder, EGG's isolated
Debugger context (invoked only on Gate 0/1/2 failure), QiMeng's Macro-Prescription
to Micro-HIP-Coding split, and BW1000 (gfx936) microarchitecture guardrails.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from optimization.hip_multishape import ABIContract, load_hip_regime_config

ARMS = ("full_isa_pmc", "wall_only", "blind_hip", "single_agent")

JUDGE_SYSTEM = """你是 BW1000 (gfx936, DTK 25.04.2) 多形状原生 HIP 算子诊断与处方 Agent（Judge）。
硬件硬事实：80 CU、Wave64、64 KiB LDS、256 VGPR、AGPR=0（v_mmac FP32 累加器直接占用 VGPR）。
禁止假设存在 NVIDIA NCU 指标、Warp32 或 AMD CDNA MFMA/AGPR。
仅返回符合 JSON Schema 的单轴优化处方（每次只选一个主要机制，优先针对未达 1.5x 或高耗时形状族；跳过近 4us 的极小 decode 族）。"""

CODER_SYSTEM = """你是 BW1000 (gfx936, DTK 25.04.2) 宏参数化原生 HIP 微编码 Agent（Coder）。
必须严格遵守：
1. 入口必须为 extern "C" __global__ void <symbol>(...)，仅接受只读/输出张量设备指针，严禁传入 int 维度标量；
2. 必须通过编译期宏 HIP_DIM_<AXIS> / HIP_NUMEL 实现同族多形状通用，严禁硬编码单一形状尺寸；
3. 严禁使用 CUDA API（wmma/cp.async/__shfl_*_sync/0xffffffff）或 CDNA MFMA（__builtin_amdgcn_mfma_*）；
4. 预置头文件已自动注入，严禁在源码中重定义任何 hlk_* 函数或 typedef！直接调用：
   - 类型换算：hlk_f16_to_f32(__half)、hlk_f32_to_f16_rn(float)；
   - Wave64 归约：hlk_wave64_sum_f32(float)、hlk_wave64_max_f32(float)；
   - 多 Wave 块归约（支持 64~1024 线程，传 __shared__ float smem[16]）：hlk_block_sum_f32(val, smem)、hlk_block_max_f32(val, smem)；
   - 实卡验证的 gfx936 16x16x16 MMAC（AGPR=0，3 参数）：hlk_f16x4 / hlk_f32x4 与 hlk_mmac_f32_16x16x16_f16(va, vb, vc)，其中 lane=threadIdx.x&63, r=lane&15, g=lane>>4, va[i]=A[r, g*4+i], vb[i]=B[g*4+i, r], 输出 vc[i] 对应 C[hlk_mmac_c_row(lane,i), hlk_mmac_c_col(lane)] = C[i*4+g, r]（行主序合并写出）；
   - MatMul+Bias+SiLU 两次 FP16 舍入后处理：hlk_dual_round_bias_silu_f16(acc_f32, bias[col])；
5. 严格遵守数值契约与中间 FP16 舍入顺序，同步返回合法的符号化 launch_spec（grid_expr 3 个字符串与 shared_bytes_expr 1 个字符串，可用 M/N/K 或 HIP_DIM_M/HIP_DIM_N/HIP_DIM_K/ceildiv）。仅返回 JSON。"""

DEBUGGER_SYSTEM = """你是 BW1000 (gfx936) HIP 契约与数值隔离修复 Agent（Debugger）。
你仅在 Gate 0 静态预检、Gate 1 hipcc 编译或 Gate 2 runner.evaluate 多形状正确性失败时被唤醒。
请基于精确的错误定位（ABI/方言错误、编译行号或首个数值超差形状/case），做最小必要修复，保持指针 ABI 与多形状宏参数化。仅返回 JSON。"""

SINGLE_AGENT_SYSTEM = """你是 BW1000 (gfx936) 单上下文多形状 HIP 优化 Agent（消融对照臂）。
根据多形状计分板、硬件事实与历史尝试，直接输出本轮处方、宏参数化 HIP 源码与符号化 launch_spec。仅返回 JSON。"""

LAUNCH_SPEC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "symbol": {"type": "string"},
        "block": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3},
        "grid_expr": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3},
        "shared_bytes_expr": {"type": "string"},
    },
    "required": ["symbol", "block", "grid_expr", "shared_bytes_expr"],
    "additionalProperties": False,
}

SPLIT_RULE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "parent_regime": {"type": "string"},
        "child_regime": {"type": "string"},
        "expr": {"type": "string"},
        "op": {"type": "string", "enum": [">", ">=", "<", "<="]},
        "threshold": {"type": "integer"},
    },
    "required": ["parent_regime", "child_regime", "expr", "op", "threshold"],
    "additionalProperties": False,
}

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["optimize", "split_regime", "stop"]},
        "target_regime_id": {"type": "string"},
        "bottleneck_class": {"type": "string"},
        "primitive_id": {"type": "string"},
        "launch_plan": LAUNCH_SPEC_SCHEMA,
        "split_rule": SPLIT_RULE_SCHEMA,
        "hypothesis": {"type": "string"},
        "falsification": {"type": "string"},
    },
    "required": ["action", "target_regime_id", "bottleneck_class", "primitive_id", "hypothesis", "falsification"],
    "additionalProperties": False,
}

CODER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "symbol": {"type": "string"},
        "hip_source": {"type": "string"},
        "launch_spec": LAUNCH_SPEC_SCHEMA,
        "change_summary": {"type": "string"},
    },
    "required": ["symbol", "hip_source", "launch_spec", "change_summary"],
    "additionalProperties": False,
}

# Legacy hip_campaign accepts a unified diff anchored to one parent.
CODER_PATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "symbol": {"type": "string"},
        "patch": {"type": "array", "items": {"type": "string", "maxLength": 16384}, "minItems": 4, "maxItems": 20000},
        "base_source_sha256": {"type": "string"},
        "launch_spec": LAUNCH_SPEC_SCHEMA,
        "change_summary": {"type": "string"},
        "changed_regions": {"type": "array", "items": {"type": "string"}},
        "locked_regions_preserved": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["symbol", "patch", "base_source_sha256", "launch_spec", "change_summary"],
    "additionalProperties": False,
}

DEBUGGER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "symbol": {"type": "string"},
        "hip_source": {"type": "string"},
        "launch_spec": LAUNCH_SPEC_SCHEMA,
        "root_cause": {"type": "string"},
    },
    "required": ["symbol", "hip_source", "launch_spec", "root_cause"],
    "additionalProperties": False,
}

SINGLE_AGENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["optimize", "stop"]},
        "target_regime_id": {"type": "string"},
        "primitive_id": {"type": "string"},
        "symbol": {"type": "string"},
        "hip_source": {"type": "string"},
        "launch_spec": LAUNCH_SPEC_SCHEMA,
        "hypothesis": {"type": "string"},
    },
    "required": ["action", "target_regime_id", "primitive_id", "symbol", "hip_source", "launch_spec", "hypothesis"],
    "additionalProperties": False,
}


def filter_feedback_for_arm(
    arm: str,
    scoreboard: Mapping[str, Any],
    isa_report: Mapping[str, Any] | None,
    pmc_diff: Mapping[str, Any] | None,
    history: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Enforce strict information isolation across the 4 experimental ablation arms."""
    if arm not in ARMS:
        raise ValueError(f"unsupported ablation arm: {arm!r}")

    if arm == "blind_hip":
        blind_board = {
            rid: {
                "shapes": [
                    {"shape_id": s["shape_id"], "values": s["values"]}
                    for s in entry.get("shapes", [])
                ],
                "skip_default_search": entry.get("skip_default_search", False),
                "bottleneck_prior": entry.get("bottleneck_prior", ""),
                "variant_source": entry.get("variant_source", "G0"),
            }
            for rid, entry in scoreboard.items()
        }
        blind_hist = [
            {
                "round": h.get("round"),
                "target_regime_id": h.get("target_regime_id"),
                "primitive_id": h.get("primitive_id"),
                "gate_outcome": h.get("gate_outcome"),
            }
            for h in history
        ]
        return {"scoreboard": blind_board, "history": blind_hist}

    if arm == "wall_only":
        wall_hist = [
            {
                "round": h.get("round"),
                "target_regime_id": h.get("target_regime_id"),
                "primitive_id": h.get("primitive_id"),
                "gate_outcome": h.get("gate_outcome"),
                "regime_geomean_min": h.get("regime_geomean_min"),
                "min_speedups": h.get("min_speedups"),
            }
            for h in history
        ]
        return {"scoreboard": dict(scoreboard), "history": wall_hist}

    # full_isa_pmc and single_agent see curated static ISA + dynamic PMC parent-candidate diff
    full_hist = [
        {
            "round": h.get("round"),
            "target_regime_id": h.get("target_regime_id"),
            "primitive_id": h.get("primitive_id"),
            "gate_outcome": h.get("gate_outcome"),
            "regime_geomean_min": h.get("regime_geomean_min"),
            "min_speedups": h.get("min_speedups"),
            "evidence_diff": h.get("evidence_diff"),
            "suggested_split": h.get("suggested_split"),
        }
        for h in history
    ]
    return {
        "scoreboard": dict(scoreboard),
        "static_isa": dict(isa_report) if isa_report else None,
        "parent_candidate_diff": dict(pmc_diff) if pmc_diff else None,
        "history": full_hist,
    }


def _controller_context(locked_target_regime: str | None,
                        measurement_policy: Mapping[str, Any] | None) -> dict[str, Any]:
    context: dict[str, Any] = {}
    if locked_target_regime is not None:
        context["controller_lock"] = {
            "target_regime_id": locked_target_regime,
            "target_is_controller_selected": True,
            "model_must_not_change_target": True,
        }
    if measurement_policy is not None:
        context["measurement_policy"] = dict(measurement_policy)
    return context


def build_judge_payload(
    *,
    arm: str,
    task_key: str,
    abi: ABIContract,
    scoreboard: Mapping[str, Any],
    isa_report: Mapping[str, Any] | None,
    pmc_diff: Mapping[str, Any] | None,
    history: Sequence[Mapping[str, Any]],
    round_index: int,
    max_rounds: int,
    config: Mapping[str, Any] | None = None,
    locked_target_regime: str | None = None,
    measurement_policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = config if config is not None else load_hip_regime_config()
    family = cfg["task_family_map"][task_key]
    primitives = [p for p in cfg["primitives"] if family in p["applicable_families"]]
    filtered = filter_feedback_for_arm(arm, scoreboard, isa_report, pmc_diff, history)
    return {
        "role": "judge",
        "arm": arm,
        "task_key": task_key,
        "round": round_index,
        "max_rounds": max_rounds,
        "hardware_microarch": cfg["hardware_microarch"],
        "abi_precision_rules": list(abi.precision_rules),
        "available_primitives": primitives,
        **filtered,
        **_controller_context(locked_target_regime, measurement_policy),
    }


def validate_xgrammar_json_schema(schema: Mapping[str, Any], path: str = "$") -> list[str]:
    """Validate that a JSON Schema conforms to vLLM xgrammar strict constraints."""
    errors: list[str] = []
    if not isinstance(schema, Mapping) or not schema:
        errors.append(f"{path}: empty or non-mapping schema node is not allowed by xgrammar")
        return errors
    node_type = schema.get("type")
    if isinstance(node_type, list):
        errors.append(f"{path}: union type list {node_type!r} should be avoided for xgrammar")
    elif not isinstance(node_type, str) or not node_type:
        errors.append(f"{path}: missing explicit string 'type'")
    if node_type == "array":
        if "items" not in schema and "prefixItems" not in schema:
            errors.append(f"{path}: array node missing 'items' or 'prefixItems'")
        elif "items" in schema:
            errors.extend(validate_xgrammar_json_schema(schema["items"], f"{path}[]"))
    elif node_type == "object":
        props = schema.get("properties")
        if not isinstance(props, Mapping):
            errors.append(f"{path}: object node missing 'properties'")
        else:
            for key, sub in props.items():
                errors.extend(validate_xgrammar_json_schema(sub, f"{path}.{key}"))
    return errors


def _task_tensor_layouts(task_key: str, abi: ABIContract) -> dict[str, str]:
    """Return human- and LLM-readable contiguous row-major tensor layouts using HIP_DIM_* macros."""
    if task_key == "reduce_sum_v1":
        return {"x": "[HIP_DIM_M, HIP_DIM_N] row-major", "output": "[HIP_DIM_M, 1] row-major (float32)"}
    if task_key == "layernorm_compat_v1":
        return {
            "x": "[HIP_DIM_M, HIP_DIM_N] row-major",
            "gamma": "[HIP_DIM_N]",
            "beta": "[HIP_DIM_N]",
            "output": "[HIP_DIM_M, HIP_DIM_N] row-major",
        }
    if task_key == "rmsnorm_v1":
        return {
            "x": "[HIP_DIM_M, HIP_DIM_N] row-major",
            "weight": "[HIP_DIM_N]",
            "output": "[HIP_DIM_M, HIP_DIM_N] row-major",
        }
    if task_key == "residual_rmsnorm_v1":
        return {
            "x": "[HIP_DIM_M, HIP_DIM_N] row-major",
            "residual": "[HIP_DIM_M, HIP_DIM_N] row-major",
            "weight": "[HIP_DIM_N]",
            "output": "[HIP_DIM_M, HIP_DIM_N] row-major",
        }
    if task_key == "matmul_v1":
        return {
            "a": "[HIP_DIM_M, HIP_DIM_K] row-major",
            "b": "[HIP_DIM_K, HIP_DIM_N] row-major",
            "output": "[HIP_DIM_M, HIP_DIM_N] row-major",
        }
    if task_key == "matmul_bias_silu_v1":
        return {
            "a": "[HIP_DIM_M, HIP_DIM_K] row-major",
            "b": "[HIP_DIM_K, HIP_DIM_N] row-major",
            "bias": "[HIP_DIM_N]",
            "output": "[HIP_DIM_M, HIP_DIM_N] row-major",
        }
    shape_desc = "[" + ", ".join(f"HIP_DIM_{ax}" for ax in abi.axes) + "] contiguous"
    return {arg.name: shape_desc for arg in abi.args}


def build_coder_payload(
    *,
    task_key: str,
    abi: ABIContract,
    regime_id: str,
    regime_shapes: Sequence[Mapping[str, Any]],
    current_hip_source: str,
    prescription: Mapping[str, Any],
    current_source_sha256: str | None = None,
    target_shape_ids: Sequence[str] = (),
    patch_first: bool = False,
) -> dict[str, Any]:
    payload = {
        "role": "coder",
        "task_key": task_key,
        "regime_id": regime_id,
        "regime_shapes": [
            {"shape_id": r.get("shape_id"), "values": r.get("values")}
            for r in regime_shapes
        ],
        "abi": abi.to_dict(),
        "tensor_layouts": _task_tensor_layouts(task_key, abi),
        "expected_entry_signature": abi.expected_signature(
            prescription.get("launch_plan", {}).get("symbol", f"{task_key}_{regime_id}_hip")
        ),
        "current_hip_source": current_hip_source,
        "prescription": dict(prescription),
        "gfx936_guardrails": {
            "wavefront_size": 64,
            "agpr_supported": False,
            "matrix_intrinsic": "hlk_mmac_f32_16x16x16_f16(hlk_f16x4 va, hlk_f16x4 vb, hlk_f32x4 vc) -> 3-arg __builtin_amdgcn_mmac_f32_16x16x16f16(vb, va, vc); C[hlk_mmac_c_row(lane,i), hlk_mmac_c_col(lane)]",
            "use_shape_macros": [f"HIP_DIM_{ax}" for ax in abi.axes] + ["HIP_NUMEL"],
            "predefined_helpers_do_not_redefine": [
                "typedef _Float16 hlk_f16x4 __attribute__((ext_vector_type(4)))",
                "typedef float hlk_f32x4 __attribute__((ext_vector_type(4)))",
                "hlk_f16_to_f32(__half)",
                "hlk_f32_to_f16_rn(float)",
                "hlk_wave64_sum_f32(float)",
                "hlk_wave64_max_f32(float)",
                "hlk_block_sum_f32(float val, float* smem_16_floats)",
                "hlk_block_max_f32(float val, float* smem_16_floats)",
                "hlk_mmac_f32_16x16x16_f16(hlk_f16x4 va, hlk_f16x4 vb, hlk_f32x4 vc)",
                "hlk_mmac_c_row(int lane, int i)  // (i << 2) + (lane >> 4)",
                "hlk_mmac_c_col(int lane)         // lane & 15",
                "hlk_dual_round_bias_silu_f16(float acc_f32, __half bias_h)",
            ],
            "do_not_redefine_or_undef_macros": True,
            "launch_spec_format_note": "grid_expr must be 3 strings e.g. ['ceildiv(N, 256)', '1', '1']; shared_bytes_expr must be a string e.g. '0'. Both M/N/K and HIP_DIM_M/HIP_DIM_N/HIP_DIM_K are supported.",
            **(
                {
                    "matmul_mmac_tiling_invariant": (
                        "When using hlk_mmac_f32_16x16x16_f16, choose a 2D wave grid (waves_m, waves_n) with "
                        "block=[waves_m*waves_n*64, 1, 1] (e.g. waves_m=2, waves_n=2, block=256) and per-wave 16x16 tile counts "
                        "(TM, TN) (e.g. TM=2, TN=2 -> BM=64, BN=64, BK=16 or 32, grid=['ceildiv(HIP_DIM_N, 64)', 'ceildiv(HIP_DIM_M, 64)', '1']). "
                        "STRICTLY ensure BM == waves_m * TM * 16 and BN == waves_n * TN * 16, loop over all tm in [0, TM) and tn in [0, TN), "
                        "and write all 4 outputs i=0..3 at row = m_tile + hlk_mmac_c_row(lane, i), col = n_tile + hlk_mmac_c_col(lane) "
                        "with bounds checks (row < HIP_DIM_M && col < HIP_DIM_N) so NO output element is left unwritten (NaN). "
                        "For matmul_bias_silu_v1, ALWAYS finish each output element with hlk_dual_round_bias_silu_f16(acc, bias[col])."
                    )
                }
                if task_key in ("matmul_v1", "matmul_bias_silu_v1")
                else {}
            ),
        },
    }
    if current_source_sha256 is not None:
        payload["current_source_sha256"] = str(current_source_sha256)
    if target_shape_ids:
        payload["target_shape_ids"] = [str(v) for v in target_shape_ids]
    if patch_first:
        payload["response_mode"] = "unified_diff_lines"
    return payload


def build_debugger_payload(
    *,
    task_key: str,
    abi: ABIContract,
    regime_id: str,
    failed_stage: str,
    failure_diagnostic: Mapping[str, Any],
    failing_hip_source: str,
    failing_launch_spec: Mapping[str, Any],
    repair_attempt: int,
    optimization_hypothesis: str = "",
    primitive_id: str = "",
    target_shape_ids: Sequence[str] = (),
    parent_source_sha256: str | None = None,
) -> dict[str, Any]:
    return {
        "role": "debugger",
        "task_key": task_key,
        "regime_id": regime_id,
        "repair_attempt": repair_attempt,
        "failed_stage": failed_stage,
        "failure_diagnostic": dict(failure_diagnostic),
        "abi": abi.to_dict(),
        "failing_hip_source": failing_hip_source,
        "failing_launch_spec": dict(failing_launch_spec),
        "preservation_contract": {
            "optimization_hypothesis": str(optimization_hypothesis),
            "primitive_id": str(primitive_id),
            "target_shape_ids": [str(v) for v in target_shape_ids],
            "parent_source_sha256": parent_source_sha256,
            "must_preserve_mechanism": True,
            "must_not_introduce_new_optimization_axis": True,
        },
    }


def build_single_agent_payload(
    *,
    task_key: str,
    abi: ABIContract,
    scoreboard: Mapping[str, Any],
    isa_report: Mapping[str, Any] | None,
    pmc_diff: Mapping[str, Any] | None,
    history: Sequence[Mapping[str, Any]],
    current_hip_by_regime: Mapping[str, str],
    round_index: int,
    max_rounds: int,
    config: Mapping[str, Any] | None = None,
    locked_target_regime: str | None = None,
    measurement_policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = config if config is not None else load_hip_regime_config()
    filtered = filter_feedback_for_arm("single_agent", scoreboard, isa_report, pmc_diff, history)
    return {
        "role": "single_agent",
        "arm": "single_agent",
        "task_key": task_key,
        "round": round_index,
        "max_rounds": max_rounds,
        "hardware_microarch": cfg["hardware_microarch"],
        "abi": abi.to_dict(),
        "current_hip_by_regime": dict(current_hip_by_regime),
        **filtered,
        **_controller_context(locked_target_regime, measurement_policy),
    }


@contextlib.contextmanager
def _cross_platform_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        import fcntl

        with lock_path.open("a+") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    else:
        yield


class RoleDispatcher(Protocol):
    def invoke(
        self,
        role: str,
        system_prompt: str,
        payload: Mapping[str, Any],
        schema: Mapping[str, Any],
        directory: Path,
        timeout_seconds: float,
    ) -> tuple[dict[str, Any], dict[str, Any]]: ...


class LiveModelRoleDispatcher:
    """Invoke the project's registered OpenAI-compatible backend with immutable request/response receipts."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        self.config = dict(model_config)

    def invoke(
        self,
        role: str,
        system_prompt: str,
        payload: Mapping[str, Any],
        schema: Mapping[str, Any],
        directory: Path,
        timeout_seconds: float,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        from agent.model_backends import MAX_REQUEST, MAX_RESPONSE, dispatch_before_deadline, get_backend

        directory.mkdir(parents=True, exist_ok=True)
        backend = get_backend(self.config)
        req_obj = backend.request(self.config, system_prompt, dict(payload), dict(schema))
        body = json.dumps(req_obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(body) > MAX_REQUEST:
            raise ValueError("model request exceeds 1 MiB limit")

        req_path = directory / "request.json"
        resp_path = directory / "response.json"
        state_path = directory / "request-state.json"

        with _cross_platform_lock(directory / ".request.lock"):
            if req_path.exists():
                if req_path.read_bytes() != body:
                    raise ValueError(f"outbound {role} request changed on resume")
                if not resp_path.exists():
                    raise ConnectionError(f"{role} response unknown after prior dispatch")
            else:
                req_path.write_bytes(body)
                started = time.time()
                state: dict[str, Any] = {
                    "schema_version": 1,
                    "role": role,
                    "status": "dispatched",
                    "started": started,
                    "request_sha256": hashlib.sha256(body).hexdigest(),
                    "model": self.config.get("name"),
                }
                state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
                raw = dispatch_before_deadline(backend, self.config, body, min(timeout_seconds, self.config.get("timeout_seconds", 180)))
                resp_path.write_bytes(raw)
                state.update(
                    status="response_received",
                    seconds=round(time.time() - started, 4),
                    response_sha256=hashlib.sha256(raw).hexdigest(),
                )
                state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

            state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
            try:
                raw = resp_path.read_bytes()
                if len(raw) > MAX_RESPONSE:
                    raise ValueError("model response exceeds 2 MiB limit")
                reply = backend.decode(self.config, raw)
                cleaned_text = reply.text.strip()
                if cleaned_text.startswith("```"):
                    lines = cleaned_text.splitlines()
                    if lines and lines[0].startswith("```"):
                        lines = lines[1:]
                    if lines and lines[-1].strip() == "```":
                        lines = lines[:-1]
                    cleaned_text = "\n".join(lines).strip()
                parsed = json.loads(cleaned_text)
            except ValueError as exc:
                state.update(status="decode_failed", error=str(exc))
                state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
                raise
            usage = {
                "role": role,
                "model": reply.model,
                "request_bytes": len(body),
                "response_bytes": len(raw),
                **reply.usage,
            }
            state.update(status="parsed", usage=usage)
            state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
            return parsed, usage


class ScriptedModelDispatcher:
    """Deterministic offline dispatcher for unit tests and replay audits (writes real receipts)."""

    def __init__(self, responses: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
        self._queues: dict[str, list[dict[str, Any]]] = {
            role: [dict(item) for item in items] for role, items in responses.items()
        }
        self.recorded_payloads: list[tuple[str, dict[str, Any]]] = []

    def invoke(
        self,
        role: str,
        system_prompt: str,
        payload: Mapping[str, Any],
        schema: Mapping[str, Any],
        directory: Path,
        timeout_seconds: float,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        directory.mkdir(parents=True, exist_ok=True)
        payload_copy = json.loads(json.dumps(payload, ensure_ascii=False))
        self.recorded_payloads.append((role, payload_copy))
        req_bytes = json.dumps(
            {"role": role, "system": system_prompt, "payload": payload_copy},
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        (directory / "request.json").write_bytes(req_bytes)

        queue = self._queues.get(role)
        if not queue:
            raise RuntimeError(f"no scripted response remaining for role {role!r}")
        reply_obj = queue.pop(0)
        resp_bytes = json.dumps(reply_obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
        (directory / "response.json").write_bytes(resp_bytes)
        usage = {
            "role": role,
            "model": "scripted-offline",
            "prompt_tokens": max(1, len(req_bytes) // 4),
            "completion_tokens": max(1, len(resp_bytes) // 4),
            "total_tokens": max(2, (len(req_bytes) + len(resp_bytes)) // 4),
        }
        state = {
            "schema_version": 1,
            "role": role,
            "status": "parsed",
            "request_sha256": hashlib.sha256(req_bytes).hexdigest(),
            "response_sha256": hashlib.sha256(resp_bytes).hexdigest(),
            "usage": usage,
        }
        (directory / "request-state.json").write_text(
            json.dumps(state, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return reply_obj, usage
