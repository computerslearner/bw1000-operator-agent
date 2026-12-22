"""Shape descriptors and geometric regimes for HIP portfolio optimization.

The regime is a routing hypothesis.  It never replaces measured Profile facts
and it never authorizes a candidate to run outside its declared shape scope.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class ShapeDescriptor:
    task_key: str
    shape_id: str
    dims: tuple[int, ...]
    axes: tuple[str, ...]
    dtype: str
    layout: str
    stage: str
    regime_id: str
    features: Mapping[str, Any]
    source_scope: str = "shape_specific"

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_key": self.task_key,
            "shape_id": self.shape_id,
            "dims": list(self.dims),
            "axes": list(self.axes),
            "dtype": self.dtype,
            "layout": self.layout,
            "stage": self.stage,
            "regime_id": self.regime_id,
            "features": dict(self.features),
            "source_scope": self.source_scope,
        }


def _positive_dims(dims: Sequence[int]) -> tuple[int, ...]:
    if isinstance(dims, (str, bytes)) or not dims or any(type(v) is not int or v <= 0 for v in dims):
        raise ValueError("shape dimensions must be positive integers")
    return tuple(int(v) for v in dims)


def classify_shape_regime(task_key: str, dims: Sequence[int]) -> tuple[str, dict[str, Any], tuple[str, ...]]:
    """Classify a registered shape using geometry only.

    Dynamic hardware fields are deliberately absent.  They are supplied later
    by :mod:`optimization.hip_metric_router` and remain unknown when missing.
    """
    values = _positive_dims(dims)
    if task_key in {"reduce_sum_v1", "reduce_sum_fp32_v1"}:
        if len(values) != 2:
            raise ValueError("ReduceSum shapes must be [M, N]")
        m, n = values
        tail_ratio = 0.0 if n % 8 == 0 else float(n % 8) / float(n)
        features = {
            "M": m,
            "N": n,
            "rows": m,
            "reduction_length": n,
            "reduction_axis": "N",
            "N_mod_2": n % 2,
            "N_mod_4": n % 4,
            "N_mod_8": n % 8,
            "tail_ratio": tail_ratio,
            "logical_bytes": 4 * m * (n + 1),
        }
        if m <= 16 and n <= 256:
            regime = "decode_short"
        elif n % 8 != 0:
            regime = "irregular_tail_reduction"
        elif m <= 64 and n >= 2048:
            regime = "long_reduction_low_rows"
        elif m >= 512 and n >= 2048:
            regime = "long_reduction_many_rows"
        elif n >= 2048:
            regime = "aligned_vector_reduction"
        else:
            regime = "balanced_reduction"
        return regime, features, ("M", "N")

    if task_key in {"matmul_v1", "matmul_bias_silu_v1"}:
        if len(values) != 3:
            raise ValueError("MatMul shapes must be [M, N, K]")
        m, n, k = values
        features = {
            "M": m,
            "N": n,
            "K": k,
            "m_mod_16": m % 16,
            "n_mod_16": n % 16,
            "k_mod_16": k % 16,
            "tail_axes": [axis for axis, value in zip(("M", "N", "K"), values) if value % 16],
            "arithmetic_work": 2 * m * n * k,
            "reduction_axis": "K",
        }
        if max(values) <= 128:
            regime = "small_decode"
        elif any(value % 16 for value in values):
            regime = "irregular_tail"
        elif n >= 2 * m and n >= 1024:
            regime = "wide_long_k"
        elif m >= 2 * n and m >= 1024:
            regime = "tall_long_k"
        elif m * n <= 262144:
            regime = "medium_cu_fill"
        else:
            regime = "large_square"
        return regime, features, ("M", "N", "K")

    raise ValueError(f"unsupported HIP shape task: {task_key!r}")


def describe_shape(
    *,
    task_key: str,
    shape_id: str,
    dims: Sequence[int],
    dtype: str,
    layout: str,
    stage: str,
    source_scope: str = "shape_specific",
) -> ShapeDescriptor:
    if not isinstance(shape_id, str) or not shape_id:
        raise ValueError("shape_id must be a non-empty string")
    if source_scope not in {"shape_specific", "regime_family", "global"}:
        raise ValueError("invalid shape source scope")
    regime, features, axes = classify_shape_regime(task_key, dims)
    return ShapeDescriptor(
        task_key=task_key,
        shape_id=shape_id,
        dims=tuple(int(v) for v in dims),
        axes=axes,
        dtype=str(dtype),
        layout=str(layout),
        stage=str(stage),
        regime_id=regime,
        features=features,
        source_scope=source_scope,
    )

