"""Compact metric cards and shape-aware skill routing for the single Agent."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from optimization.hip_shape_regimes import ShapeDescriptor

UNKNOWN = "unknown"


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class MetricCard:
    critical_metrics: Mapping[str, Any]
    unknown_fields: tuple[str, ...]
    source_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "critical_metrics": dict(self.critical_metrics),
            "unknown_fields": list(self.unknown_fields),
            "source_ids": list(self.source_ids),
        }


@dataclass(frozen=True)
class ShapeRoute:
    shape_id: str
    regime_id: str
    selected_skill: str
    selected_axis: str
    confidence: str
    reason: str
    evidence_ids: tuple[str, ...]
    required_measurements: tuple[str, ...] = ()
    target_scope: str = "shape_specific"
    metric_card: MetricCard | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape_id": self.shape_id,
            "regime_id": self.regime_id,
            "selected_skill": self.selected_skill,
            "selected_axis": self.selected_axis,
            "confidence": self.confidence,
            "reason": self.reason,
            "evidence_ids": list(self.evidence_ids),
            "required_measurements": list(self.required_measurements),
            "target_scope": self.target_scope,
            "metric_card": self.metric_card.to_dict() if self.metric_card else None,
        }


def _section(record: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = record.get(name)
    return value if isinstance(value, Mapping) else {}


def build_metric_card(profile: Mapping[str, Any], *, max_critical: int = 4) -> MetricCard:
    """Select a small, evidence-linked metric view for one model round."""
    if max_critical < 1:
        raise ValueError("max_critical must be positive")
    static = _section(profile, "static")
    timing = _section(profile, "timing")
    dynamic = _section(profile, "dynamic")
    selected: dict[str, Any] = {}
    source_ids: list[str] = []
    priority = (
        ("static_mmac_instructions", static.get("static_mmac_instructions")),
        ("cu_busy_percent", dynamic.get("cu_busy_percent")),
        ("occupancy", dynamic.get("occupancy")),
        ("dram_bandwidth_utilization", dynamic.get("dram_bandwidth_utilization")),
        ("stall_reason", dynamic.get("stall_reason")),
        ("vgpr_per_thread", static.get("vgpr_per_thread")),
        ("lds_bytes", static.get("lds_bytes")),
        ("kernel_median_us", timing.get("kernel_median_us")),
        ("complete_call_median_us", timing.get("complete_call_median_us")),
    )
    for key, value in priority:
        if value is None or value == UNKNOWN:
            continue
        selected[key] = value
        source_ids.append(f"profile.{key}")
        if len(selected) >= max_critical:
            break
    unknown = tuple(
        key for key in (
            "occupancy", "dram_bytes", "dram_bandwidth_bytes_per_second",
            "mmac_utilization", "lds_bank_conflicts", "stall_reason",
        ) if dynamic.get(key) in (None, UNKNOWN)
    )
    return MetricCard(selected, unknown, tuple(source_ids))


def _dynamic_number(dynamic: Mapping[str, Any], *names: str) -> float | None:
    for name in names:
        value = dynamic.get(name)
        if _number(value):
            return float(value)
    return None


def route_shape_optimization(
    *,
    descriptor: ShapeDescriptor,
    profile: Mapping[str, Any],
    max_critical_metrics: int = 4,
) -> ShapeRoute:
    """Choose one shape-conditioned skill without inventing unknown counters."""
    card = build_metric_card(profile, max_critical=max_critical_metrics)
    static = _section(profile, "static")
    dynamic = _section(profile, "dynamic")
    evidence = list(card.source_ids)

    cu_busy = _dynamic_number(dynamic, "cu_busy_percent", "gpu_busy_percent")
    if cu_busy is not None and cu_busy < 35.0:
        evidence.append("profile.dynamic.cu_busy_percent")
        return ShapeRoute(
            descriptor.shape_id, descriptor.regime_id, "parallel_mapping_probe", "parallel_mapping",
            "measured", "measured CU activity is low", tuple(dict.fromkeys(evidence)),
            target_scope=descriptor.source_scope, metric_card=card,
        )

    dram_util = _dynamic_number(dynamic, "dram_bandwidth_utilization", "dram_utilization_percent")
    stall = dynamic.get("stall_reason")
    if (dram_util is not None and dram_util >= 80.0) or (isinstance(stall, str) and "memory" in stall.lower()):
        evidence.append("profile.dynamic.memory_path")
        return ShapeRoute(
            descriptor.shape_id, descriptor.regime_id, "memory_pipeline_probe", "memory_pipeline",
            "measured", "memory throughput or memory stall is dominant", tuple(dict.fromkeys(evidence)),
            target_scope=descriptor.source_scope, metric_card=card,
        )

    if descriptor.task_key in {"matmul_v1", "matmul_bias_silu_v1"}:
        mmac = static.get("static_mmac_instructions")
        if mmac == 0:
            evidence.append("profile.static.static_mmac_instructions")
            return ShapeRoute(
                descriptor.shape_id, descriptor.regime_id, "matrix_instruction_probe", "algorithm_structure",
                "measured_static_plus_hypothesis", "no static matrix instruction was observed", tuple(dict.fromkeys(evidence)),
                required_measurements=("dynamic_compute_utilization",),
                target_scope=descriptor.source_scope, metric_card=card,
            )

    if descriptor.task_key in {"reduce_sum_v1", "reduce_sum_fp32_v1"}:
        features = descriptor.features
        if descriptor.regime_id == "aligned_vector_reduction":
            return ShapeRoute(
                descriptor.shape_id, descriptor.regime_id, "reduce_sum_vectorization", "memory_pipeline",
                "geometric_prediction", "aligned long reduction is a vectorization candidate", tuple(dict.fromkeys(evidence)),
                required_measurements=("global_load_instruction_delta",),
                target_scope=descriptor.source_scope, metric_card=card,
            )
        if descriptor.regime_id == "long_reduction_low_rows":
            return ShapeRoute(
                descriptor.shape_id, descriptor.regime_id, "reduce_sum_split_reduction", "algorithm_structure",
                "geometric_prediction", "long reduction with few rows may underfill the device", tuple(dict.fromkeys(evidence)),
                required_measurements=("cu_busy_percent", "complete_call_merge_cost"),
                target_scope=descriptor.source_scope, metric_card=card,
            )
        if descriptor.regime_id == "irregular_tail_reduction":
            return ShapeRoute(
                descriptor.shape_id, descriptor.regime_id, "reduce_sum_tail_safe", "shape_dispatch",
                "measured_geometry", "reduction length has a nonzero tail ratio", tuple(dict.fromkeys(evidence)),
                required_measurements=("tail_correctness",),
                target_scope="shape_specific", metric_card=card,
            )

    return ShapeRoute(
        descriptor.shape_id, descriptor.regime_id, "measurement_required", "measurement",
        "insufficient_evidence", "no measured route is currently justified", tuple(dict.fromkeys(evidence)),
        required_measurements=("shape_relevant_profile",), target_scope=descriptor.source_scope, metric_card=card,
    )

