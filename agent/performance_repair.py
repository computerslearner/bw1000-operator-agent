"""Performance-feedback v1 and bounded repair_performance admission.

This module never turns a screening timing into a gain.  It packages the
complete-call observation, rejects repeated schedules, and leaves compilation
and timing to the existing device pipeline.
"""
from __future__ import annotations

import copy
from typing import Any

from . import controller_v2


SYSTEM = """你是 BW1000/gfx936 的性能退化修复 Agent。只输出 Proposal v2 JSON，不输出 Markdown、源码块或额外字段。
performance_feedback v1 是完整调用证据：candidate 稳定慢于 parent。先解释观察和反证，再选择一个不同于历史 mechanism 的 execution_schedule 机制。semantic_contract 必须逐字保持，route 必须是 repair_performance。
LayerNorm 禁止只改 threads/tile；必须在 row_cache/vectorized_load/reduction_mapping 中选择尚未尝试的机制，并保持整行缓存、FP32均值/中心化方差、epsilon和仿射。MatMul 必须说明 M/N/K tile、wave/threads、K-stage、LDS字节和寄存器预测；只改 threads 且没有 MMA/LDS/流水变化会被拒绝。预测字段 source=prediction，不能冒充实测。
编辑必须包含 file、唯一上下文锚点、old_hash、new_text、expected_match_count=1 和 shape guard。若没有保持 semantic_contract 且有硬件依据的新机制，输出 action=noop、edits=[]、expected_schedule_delta={}。不得重复已有 execution_schedule fingerprint。"""


PERFORMANCE_FIELDS = (
    "task", "shape", "pci", "parent_candidate", "candidate",
    "parent_median_us", "candidate_median_us", "speedup", "reference_iqr",
    "candidate_iqr", "device_graph_diff", "semantic_contract_fingerprint",
    "execution_schedule_fingerprint", "hardware_evidence_ids", "failure_class",
)


def performance_feedback(*, task: str, shape: str, pci: str,
                         parent_candidate: str, candidate: str,
                         parent_median_us: float, candidate_median_us: float,
                         reference_iqr: float, candidate_iqr: float,
                         device_graph_diff: Any,
                         semantic_contract_fingerprint: str,
                         execution_schedule_fingerprint: str,
                         hardware_evidence_ids: list[str],
                         failure_class: str = "performance_regression",
                         **extra: Any) -> dict[str, Any]:
    if parent_median_us <= 0 or candidate_median_us <= 0:
        raise ValueError("complete-call medians must be positive")
    if reference_iqr < 0 or candidate_iqr < 0:
        raise ValueError("IQR cannot be negative")
    result = {
        "task": task, "shape": shape, "pci": pci,
        "parent_candidate": parent_candidate, "candidate": candidate,
        "parent_median_us": float(parent_median_us),
        "candidate_median_us": float(candidate_median_us),
        "speedup": float(parent_median_us / candidate_median_us),
        "reference_iqr": float(reference_iqr), "candidate_iqr": float(candidate_iqr),
        "device_graph_diff": copy.deepcopy(device_graph_diff),
        "semantic_contract_fingerprint": semantic_contract_fingerprint,
        "execution_schedule_fingerprint": execution_schedule_fingerprint,
        "hardware_evidence_ids": list(hardware_evidence_ids),
        "failure_class": failure_class,
    }
    result.update(extra)
    return result


def validate_feedback(value: dict[str, Any], *, semantic_fingerprint: str | None = None) -> dict[str, Any]:
    if not isinstance(value, dict) or not set(PERFORMANCE_FIELDS).issubset(value):
        raise ValueError("performance_feedback v1 fields incomplete")
    for key in ("parent_median_us", "candidate_median_us", "speedup",
                "reference_iqr", "candidate_iqr"):
        if not isinstance(value[key], (int, float)):
            raise ValueError(f"performance feedback {key} must be numeric")
    if value["parent_median_us"] <= 0 or value["candidate_median_us"] <= 0:
        raise ValueError("performance feedback medians must be positive")
    expected = value["parent_median_us"] / value["candidate_median_us"]
    if abs(expected - value["speedup"]) > 1e-9:
        raise ValueError("performance feedback speedup does not match medians")
    if semantic_fingerprint and value["semantic_contract_fingerprint"] != semantic_fingerprint:
        raise ValueError("performance feedback semantic fingerprint changed")
    if not value["hardware_evidence_ids"] or not value["device_graph_diff"]:
        raise ValueError("performance feedback needs graph and hardware evidence")
    return value


def gate(speedup: float, reference_iqr: float, candidate_iqr: float) -> dict[str, Any]:
    passed = speedup >= 1.03 and reference_iqr <= 0.10 and candidate_iqr <= 0.10
    return {"passed": passed, "minimum_speedup": 1.03, "max_iqr": 0.10,
            "speedup": speedup, "reference_iqr": reference_iqr,
            "candidate_iqr": candidate_iqr,
            "reason": "stable_gain" if passed else "retained_parent"}


def repair_prompt_context(*, feedback: dict[str, Any], parent_semantic: dict[str, Any],
                          parent_schedule: dict[str, Any], hardware: dict[str, Any],
                          mechanism_history: list[str], current_best_f: dict[str, Any],
                          pytorch_reference: dict[str, Any], editable_anchors: list[dict[str, Any]],
                          operator_skill: str, g0_reference: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fixed F3 template: observation, refutation, new mechanism, prediction, stop."""
    return {
        "observation": {
            "performance_feedback_v1": copy.deepcopy(feedback),
            "candidate_is_regressed": feedback["candidate_median_us"] > feedback["parent_median_us"],
            "stable": max(feedback["reference_iqr"], feedback["candidate_iqr"]) <= 0.10,
        },
        "refutation": "原 execution_schedule 假设导致稳定退化；解释启动、访存、LDS、寄存器或矩阵利用率反证",
        "parent_F": {"candidate": feedback["parent_candidate"], "schedule": parent_schedule},
        "G0_reference": copy.deepcopy(g0_reference or {}),
        "current_best_F": copy.deepcopy(current_best_f),
        "pytorch_reference": copy.deepcopy(pytorch_reference),
        "semantic_contract": copy.deepcopy(parent_semantic),
        "hardware_snapshot": copy.deepcopy(hardware),
        "mechanisms_already_tried": sorted(set(mechanism_history)),
        "editable_anchors": copy.deepcopy(editable_anchors),
        "operator_skill": operator_skill,
        "template": {
            "observation": "candidate 比 parent 慢多少、IQR 是否稳定、device graph 改变了什么",
            "refutation": "原假设为何失败以及具体资源反证",
            "new_mechanism": "必须不同于 mechanisms_already_tried",
            "prediction": "median_us,waves,threads,LDS,registers,occupancy,MMAC; source=prediction",
            "stop_condition": "无法保持 semantic_contract 且提出有硬件依据的新机制时 action=noop",
        },
    }


def validate_repair(proposal: dict[str, Any], *, task: str, shape: str,
                    hardware_evidence_ids: set[str], parent_semantic: dict[str, Any],
                    candidate_semantic: dict[str, Any], parent_schedule: dict[str, Any],
                    candidate_schedule: dict[str, Any], historical_fingerprints: set[str],
                    performance: dict[str, Any]) -> dict[str, Any]:
    if proposal.get("route") != "repair_performance":
        raise ValueError("repair_performance route required")
    if proposal.get("action") not in {"repair", "noop"}:
        raise ValueError("repair_performance action must be repair or noop")
    if proposal.get("shape_ids") != [shape]:
        raise ValueError("repair shape must be the registered target only")
    feedback = validate_feedback(performance, semantic_fingerprint=controller_v2.fingerprint(parent_semantic))
    if proposal.get("action") == "noop":
        if proposal.get("edits") or proposal.get("expected_schedule_delta"):
            raise ValueError("noop cannot carry edits or schedule delta")
        return {"status": "noop", "performance_feedback": feedback}
    checked = controller_v2.validate_proposal(
        proposal, task=task, shape_ids={shape}, hardware_evidence_ids=hardware_evidence_ids,
        parent_semantic=parent_semantic, candidate_semantic=candidate_semantic,
        parent_schedule=parent_schedule, candidate_schedule=candidate_schedule)
    if checked["semantic_contract_fingerprint"] != performance["semantic_contract_fingerprint"]:
        raise ValueError("semantic fingerprint differs from performance feedback")
    if checked["execution_schedule_fingerprint"] in historical_fingerprints:
        raise ValueError("repeated execution_schedule fingerprint")
    delta = proposal.get("expected_schedule_delta", {})
    parameter_keys = {"threads", "tile", "launch"}
    if task == "layernorm_compat_v1" and set(delta).issubset(parameter_keys):
        raise ValueError("LayerNorm parameter_only repair rejected")
    if task == "matmul_v1":
        structural = {"mma", "mfma", "lds", "LDS", "tile", "block", "pipeline", "stage", "grid"}
        if not set(delta).intersection(structural):
            raise ValueError("MatMul threads-only repair rejected")
    if proposal.get("mechanism") in set():
        raise ValueError("unreachable mechanism guard")
    return {"status": "accepted", "performance_feedback": feedback, **checked}


__all__ = ["PERFORMANCE_FIELDS", "performance_feedback", "validate_feedback", "gate",
           "repair_prompt_context", "validate_repair"]
