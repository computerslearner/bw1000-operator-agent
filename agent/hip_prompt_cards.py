"""Bounded prompt cards for the one-model, multi-mode HIP Agent.

The cards are deliberately short.  They encode the repository's documented
EGG/CudaForge adaptation and BW1000 facts without copying full papers or old
campaign transcripts into every request.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from optimization.hip_skill_cards import get_skill_card


@dataclass(frozen=True)
class HIPPromptCard:
    card_id: str
    mode: str
    objective: str
    required_output: tuple[str, ...]
    rules: tuple[str, ...]
    source_refs: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_id": self.card_id,
            "mode": self.mode,
            "objective": self.objective,
            "required_output": list(self.required_output),
            "rules": list(self.rules),
            "source_refs": list(self.source_refs),
        }


_COMMON_RULES = (
    "目标设备只按上下文中的当前 BW1000/HCU 快照判断，gfx936、Wave64、80 CU、64 KiB LDS 是静态事实。",
    "没有实测的 occupancy、DRAM bytes、动态 MMAC 利用率、stall 或 bank conflict 必须保持 unknown。",
    "每次只处理一个 shape、一个 skill card 和一个优化轴。不能把一个 shape 的收益推广到其它 shape。",
    "保持 frozen G0 的设备指针 ABI、输入只读、数值舍入顺序、输出生命周期和 shape-specific 绑定。",
    "禁止 CUDA warp32、wmma、PTX、cp.async、CUDA mask 和 CDNA MFMA/AGPR 假设。",
    "正确性和生命周期闸门先于性能。失败候选不能成为下一次父版。",
)


_CARDS: dict[tuple[str, str], HIPPromptCard] = {}
for _mode, _objective, _required in (
    (
        "diagnosis",
        "根据 shape regime、压缩 Profile 和硬件事实提出一个可证伪的瓶颈假设。证据不足时只请求补测。",
        ("target_shape", "regime", "bottleneck_hypothesis", "confidence", "selected_axis", "selected_skill", "evidence_ids", "unknown_fields"),
    ),
    (
        "plan",
        "把诊断收敛为一个 shape-specific 机制计划，明确源码区域、预期设备证据、证伪条件和 G0 回退。",
        ("target_shapes", "candidate_scope", "mechanism", "selected_axis", "source_regions", "expected_changes", "falsification", "fallback"),
    ),
    (
        "code",
        "只按已选 skill card 修改当前完整 HIP 父版，提交一个可编译的 unified patch。",
        ("action", "mechanism_family", "evidence_ids", "hypothesis", "expected_observation", "falsification", "patch", "affected_shapes", "unchanged_shapes", "risk_shapes", "fallback"),
    ),
    (
        "repair",
        "只修复当前报告的编译、正确性或生命周期错误，保留原机制、shape scope 和数值合同。",
        ("action", "mechanism_family", "evidence_ids", "hypothesis", "expected_observation", "falsification", "patch", "affected_shapes", "unchanged_shapes", "risk_shapes", "fallback"),
    ),
    (
        "decision",
        "根据已完成闸门和配对结果决定 promote、retain_g0、request_measurement 或 stop，并写出证据依据。",
        ("decision", "target_shape", "reason", "evidence_ids", "next_action", "fallback"),
    ),
):
    _CARDS[(_mode, "*")] = HIPPromptCard(
        card_id=f"hip-single-agent-{_mode}-v1",
        mode=_mode,
        objective=_objective,
        required_output=_required,
        rules=_COMMON_RULES,
        source_refs=(
            "docs/BW1000多形状HIP源码Agent优化系统设计方案.md",
            "docs/BW1000硬件感知多轮Agent优化v2实施方案.md",
            "EGG/CudaForge adaptation recorded in the HIP design plan",
        ),
    )


def get_prompt_card(mode: str, skill_id: str | None = None) -> HIPPromptCard:
    if mode not in {"diagnosis", "plan", "code", "repair", "decision"}:
        raise ValueError(f"unknown HIP prompt mode: {mode}")
    if skill_id is not None:
        get_skill_card(skill_id)
    return _CARDS[(mode, "*")]


def render_system_prompt(
    *,
    mode: str,
    skill_id: str,
    hardware_card: Mapping[str, Any],
    output_schema: Mapping[str, Any] | None = None,
    shape: Mapping[str, Any] | None = None,
    route: Mapping[str, Any] | None = None,
) -> str:
    """Render one compact system prompt.  The full context remains user input."""
    card = get_prompt_card(mode, skill_id)
    skill = get_skill_card(skill_id).to_dict()
    lines = [
        "你是 BW1000/HCU 单模型 HIP 源码优化 Agent。",
        f"当前模式：{card.mode}",
        f"当前目标：{card.objective}",
        f"当前 skill：{skill['skill_id']}，允许轴：{skill['allowed_axis']}",
        "skill 指令：" + "；".join(skill["instructions"]),
        "必需证据：" + "、".join(skill["required_evidence"]),
        "禁止修改：" + "、".join(skill["forbidden_changes"]),
        "硬件快照摘要：" + repr(dict(hardware_card)),
        "形状摘要：" + repr(dict(shape or {})),
        "路由摘要：" + repr(dict(route or {})),
        "全局规则：",
    ]
    lines.append("形状机制提示：" + regime_guidance(shape or {}, route or {}))
    lines.extend(f"- {rule}" for rule in card.rules)
    lines.append("只返回 JSON，不要 Markdown，不要解释 JSON 之外的内容。")
    lines.append("输出字段：" + ", ".join(card.required_output))
    if output_schema is not None:
        lines.append("严格匹配提供的 JSON Schema。")
    return "\n".join(lines)


def list_prompt_cards() -> tuple[str, ...]:
    return tuple(card.card_id for card in _CARDS.values())


def regime_guidance(shape: Mapping[str, Any], route: Mapping[str, Any]) -> str:
    """Return a short shape-conditioned hint derived from prior BW1000 studies."""
    task = str(shape.get("task_key", ""))
    regime = str(shape.get("regime_id", route.get("regime_id", "")))
    skill = str(route.get("selected_skill", ""))
    if task in {"matmul_v1", "matmul_bias_silu_v1"}:
        if regime == "small_decode":
            return "优先检查启动/分配开销，只有静态 ISA 和完整调用证据支持时才引入 MMAC 或大 tile。"
        if regime in {"wide_long_k", "tall_long_k", "large_square"}:
            return "先确认 K 主循环、MMAC 指令、LDS、VGPR 和 spill。融合算子必须分别记录 GEMM 与 epilogue 假设。"
        if regime == "irregular_tail":
            return "先隔离尾部路径，保持边界保护和 FP16 舍入顺序，不把整除形状的 tile 直接推广。"
    if task in {"reduce_sum_v1", "reduce_sum_fp32_v1"}:
        if regime == "aligned_vector_reduction" or skill == "reduce_sum_vectorization":
            return "只向量化对齐内区，保留标量尾部，并把完整调用中的 merge/分配成本计入。"
        if regime == "long_reduction_low_rows" or skill == "reduce_sum_split_reduction":
            return "先检查 CU 活动和二级归约成本。split-reduction 必须把 partial workspace 与第二次发射计时。"
        if regime == "irregular_tail_reduction":
            return "尾部优先保证 mask、最后元素和数值顺序，只有 shape-specific dispatch 才能进入候选。"
    if skill == "parallel_mapping_probe":
        return "只改变一个行/列/wave 工作归属轴，要求 grid 或 block 设备图发生可审计变化。"
    if skill == "memory_pipeline_probe":
        return "检查合并访问、向量宽度、LDS 生命周期和写回，不能用未知 DRAM 字段证明收益。"
    return "当前证据不足时先请求与该 shape 相关的测量，不要凭通用经验改源码。"

