"""Compact BW1000 skill cards loaded one at a time by the single Agent."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class HIPSkillCard:
    skill_id: str
    operator_families: tuple[str, ...]
    allowed_axis: str
    instructions: tuple[str, ...]
    required_evidence: tuple[str, ...]
    forbidden_changes: tuple[str, ...]
    falsification: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "operator_families": list(self.operator_families),
            "allowed_axis": self.allowed_axis,
            "instructions": list(self.instructions),
            "required_evidence": list(self.required_evidence),
            "forbidden_changes": list(self.forbidden_changes),
            "falsification": list(self.falsification),
        }


_CARDS = {
    "matrix_instruction_probe": HIPSkillCard(
        "matrix_instruction_probe", ("matmul", "matmul_bias_silu"), "algorithm_structure",
        ("Inspect the K loop and accumulator layout.",
         "Use only gfx936/HCU-supported matrix paths confirmed by compilation.",
         "Preserve FP32 accumulation and registered FP16 rounding boundaries."),
        ("profile.static.static_mmac_instructions", "profile.static.isa_summary"),
        ("host ABI", "input preparation", "output lifecycle", "numeric contract"),
        ("target ISA absent after compile", "device package unchanged", "correctness failure", "new spill"),
    ),
    "parallel_mapping_probe": HIPSkillCard(
        "parallel_mapping_probe", ("all",), "parallel_mapping",
        ("Use the measured CU activity and Wave64 launch facts.",
         "Change one work-assignment axis and make tail ownership explicit.",
         "Do not import CUDA warp32 assumptions."),
        ("profile.dynamic.cu_busy_percent", "profile.static.grid", "profile.static.block"),
        ("ABI", "numeric contract", "unmeasured CU claims"),
        ("no launch graph change", "correctness failure", "CU metric was unknown"),
    ),
    "memory_pipeline_probe": HIPSkillCard(
        "memory_pipeline_probe", ("all",), "memory_pipeline",
        ("Inspect address coalescing, repeated loads, vector width and LDS lifetime.",
         "Confirm the intended load/store change in gfx936 ISA.",
         "Keep inputs read-only and preserve output ownership."),
        ("profile.dynamic.memory_path", "profile.static.isa_summary"),
        ("ABI", "host wrapper", "unmeasured DRAM claims"),
        ("no load/store graph change", "correctness failure", "spill or LDS regression"),
    ),
    "reduce_sum_vectorization": HIPSkillCard(
        "reduce_sum_vectorization", ("reduce_sum",), "memory_pipeline",
        ("Vectorize only the aligned reduction interior.",
         "Provide a safe scalar or masked tail path.",
         "Measure complete-call time including output allocation and any merge."),
        ("shape.features.N_mod_8", "profile.static.isa_summary"),
        ("tail checks", "input protection", "reduction order contract"),
        ("vector ISA absent", "tail failure", "complete-call neutral or slower"),
    ),
    "reduce_sum_split_reduction": HIPSkillCard(
        "reduce_sum_split_reduction", ("reduce_sum",), "algorithm_structure",
        ("Split only the reduction axis and record the partial-sum merge.",
         "Include the second kernel and workspace in complete-call timing.",
         "Check cancellation, all-one and last-element cases."),
        ("shape.features.reduction_length", "profile.dynamic.cu_busy_percent"),
        ("single-shape hardcoded launch without fallback", "numeric contract", "partial timing"),
        ("merge cost erases gain", "correctness failure", "CU activity was unknown"),
    ),
    "reduce_sum_tail_safe": HIPSkillCard(
        "reduce_sum_tail_safe", ("reduce_sum",), "shape_dispatch",
        ("Keep the aligned interior fast path and isolate the tail path.",
         "Bind the source to the declared shape or monotonic regime predicate."),
        ("shape.features.tail_ratio",),
        ("cross-shape launch", "input mutation", "relaxed tolerance"),
        ("tail mismatch", "cross-shape reuse", "device graph unchanged"),
    ),
    "repair": HIPSkillCard(
        "repair", ("all",), "repair_only",
        ("Fix the reported compile or correctness error with the smallest change.",
         "Keep the original shape, mechanism and numeric contract."),
        ("compiler_error", "correctness_error", "parent_candidate_id"),
        ("new optimization axis", "host code", "evaluator", "input preparation"),
        ("different mechanism", "scope expansion", "unrelated rewrite"),
    ),
    "measurement_required": HIPSkillCard(
        "measurement_required", ("all",), "measurement",
        ("Identify the missing BW1000 measurement needed to distinguish the candidate mechanisms.",
         "Keep all absent counters explicitly unknown.",
         "Do not emit a source patch until the requested fact is collected."),
        ("route.required_measurements",),
        ("invented counters", "CUDA metric names", "HIP source rewrite before measurement"),
        ("measurement remains unavailable", "unknown field is treated as measured"),
    ),
}


def get_skill_card(skill_id: str) -> HIPSkillCard:
    try:
        return _CARDS[skill_id]
    except KeyError as exc:
        raise ValueError(f"unknown HIP skill card: {skill_id}") from exc


def list_skill_cards() -> tuple[str, ...]:
    return tuple(sorted(_CARDS))
