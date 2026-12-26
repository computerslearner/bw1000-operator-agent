"""Finite, hardware-aware strategy menus for source optimization campaigns.

The language model still proposes the source edit, but it must first select a
registered strategy.  Keeping the menu small makes the search space explicit
and lets the controller reject edits that silently combine several unrelated
optimization axes.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence


VERSION = "operator-strategy-space-v1"

_FAMILY_BY_TASK = {
    "add_relu_fp16_v1": "elementwise",
    "add_relu_fp32_v1": "elementwise",
    "op01_f32_weekly_v2": "elementwise",
    "silu_fp16_dev_v1": "elementwise",
    "swiglu_fp16_v1": "swiglu",
    "reduce_sum_v1": "reduce-sum",
    "op02_f32_weekly_v2": "reduce-sum",
    "softmax_v1": "softmax",
    "rmsnorm_v1": "rmsnorm",
    "qwen2_post_attention_rmsnorm_bf16": "qwen2-rmsnorm-bf16",
    "layernorm_compat_v1": "layernorm",
    "matmul_v1": "matmul",
    "matmul_bias_silu_v1": "matmul-bias-silu",
    "residual_rmsnorm_v1": "residual-rmsnorm",
}


# The entries are deliberately declarative.  They are guidance and validation
# facts, not a claim that any entry is faster before a same-card pair.
_MENUS = {
    "layernorm": {
        "algorithm_structure": (
            ("ln.cache_reuse", "cache_reuse", "memory_supply", ("reduction_structure",),
             "wide_rows", "read X once and reuse it for mean, variance and output",
             "a second X load remains or register/LDS pressure removes the gain"),
            ("ln.wave_grouped", "wave_grouped", "parallelism", ("reduction_structure",),
             "wide_rows", "assign independent lane groups to rows or partial reductions",
             "cross-wave synchronization or serial columns dominate the complete call"),
            ("ln.welford", "welford", "reduction_structure", ("reduction_structure",),
             "balanced_rows", "merge count, mean and M2 partials in one reduction tree",
             "division, extra state or near-constant cancellation violates the contract"),
        ),
        "parallel_mapping": (
            ("ln.wave64_rows", "wave_mapping", "parallelism", ("lane_mapping", "threads", "rows_per_block"),
             "wide_rows", "keep one wave as the basic row reduction unit",
             "the row tail or cross-wave merge regresses after A/A calibration"),
            ("ln.row_group", "row_grouping", "parallelism", ("rows_per_block", "threads"),
             "tall_batch", "amortize reduction setup across multiple rows per block",
             "rows do not divide the block or private state increases"),
        ),
        "tiling_resource": (
            ("ln.fragment_budget", "fragment_budget", "resource_pressure", ("LDS_layout",),
             "wide_rows", "keep one cached fragment within the registered resource budget",
             "device graph changes without a lower complete-call time"),
        ),
        "memory_pipeline": (
            ("ln.vector_load", "vector_load", "memory_supply", ("vector_width",),
             "wide_rows", "coalesce contiguous columns with a legal vector width",
             "tail masking or register pressure offsets the load reduction"),
            ("ln.prefetch_reuse", "prefetch_reuse", "memory_supply", ("prefetch", "pipeline_depth"),
             "wide_rows", "overlap the next row or tile load with reduction work",
             "the target backend has no measured overlap or adds synchronization"),
        ),
        "dispatch_validation": (
            ("ln.shape_fallback", "shape_fallback", "tail_handling", ("dispatch_predicate", "fallback"),
             "irregular_tail", "route only proven geometries to the specialized builder",
             "an unregistered geometry changes device code or loses tail coverage"),
        ),
    },
    "reduce-sum": {
        "algorithm_structure": (
            ("rs.wave_tree", "wave_tree", "parallelism", ("reduction_structure",),
             "wide_rows", "use wave-local partial sums before the block merge",
             "the second reduction or synchronization dominates"),
            ("rs.multirow", "multirow_block", "parallelism", ("reduction_structure",),
             "tall_batch", "process several short rows per block to amortize launch work",
             "row ownership or output lifecycle becomes invalid"),
            ("rs.vector_stream", "vector_stream", "memory_supply", ("reduction_structure",),
             "wide_rows", "stream contiguous columns through vector loads and local sums",
             "tail masking or alignment forces scalar fallback for most elements"),
        ),
        "parallel_mapping": (
            ("rs.wave64", "wave_mapping", "parallelism", ("lane_mapping", "threads", "rows_per_block"),
             "wide_rows", "map one reduction group to one wave",
             "short rows lose to launch and merge overhead"),
            ("rs.row_group", "row_grouping", "parallelism", ("rows_per_block", "threads"),
             "tall_batch", "share a block across rows with independent partials",
             "the last row or output write is duplicated or missing"),
        ),
        "tiling_resource": (
            ("rs.partial_lifetime", "partial_lifetime", "resource_pressure", ("LDS_layout",),
             "wide_rows", "keep only one partial vector per wave in LDS",
             "LDS reduction does not change or reduces occupancy"),
        ),
        "memory_pipeline": (
            ("rs.vector_prefetch", "vector_prefetch", "memory_supply", ("vector_width", "prefetch"),
             "wide_rows", "prefetch aligned column vectors while reducing the previous vector",
             "the backend adds barriers or tail branches"),
        ),
        "dispatch_validation": (
            ("rs.tail_route", "tail_route", "tail_handling", ("dispatch_predicate", "fallback"),
             "irregular_tail", "keep a scalar residual route for the final columns",
             "the residual route changes the numerical contract"),
        ),
    },
    "matmul": {
        "algorithm_structure": (
            ("mm.mmac_intrinsic", "mmac_intrinsic", "isa_path", ("algorithm_family",),
             "square", "map the registered MMAC intrinsic with its legal layouts",
             "the loaded device object lacks the MMAC opcode or the intrinsic contract fails"),
            ("mm.scalar_reuse", "scalar_reuse", "memory_supply", ("algorithm_family",),
             "rectangular", "increase A or B reuse without pretending scalar FMA is MMAC",
             "the device graph remains scalar and complete-call time regresses"),
            ("mm.fused_epilogue", "fused_epilogue", "launch_overhead", ("algorithm_family",),
             "square", "keep a legal epilogue in the GEMM launch when the task contract allows it",
             "rounding or output layout differs from the reference"),
        ),
        "parallel_mapping": (
            ("mm.wave_tile", "wave_tile", "parallelism", ("lane_mapping", "threads"),
             "square", "map one or more waves to a stable output tile",
             "wave occupancy or tail coverage regresses"),
            ("mm.fringe_mapping", "fringe_mapping", "tail_handling", ("lane_mapping",),
             "irregular_tail", "separate full tiles from residual M and N work",
             "the residual path duplicates or omits K products"),
        ),
        "tiling_resource": (
            ("mm.tile_reuse", "tile_reuse", "resource_pressure", ("BM", "BN", "BK"),
             "square", "select a legal BM, BN and BK within LDS and register budgets",
             "padding waste or occupancy dominates the reuse"),
            ("mm.wide_tile", "wide_tile", "memory_supply", ("BM", "BN", "BK"),
             "wide", "increase B-column reuse for long-wide matrices",
             "the wider tile increases tail waste or LDS pressure"),
        ),
        "memory_pipeline": (
            ("mm.lds_double_buffer", "lds_double_buffer", "memory_supply", ("LDS_layout", "pipeline_depth"),
             "square", "overlap the next K tile load with the current MMAC tile",
             "the backend lacks a legal asynchronous path or adds barriers"),
            ("mm.vectorized_tiles", "vectorized_tiles", "memory_supply", ("LDS_layout",),
             "wide", "use aligned vector loads for A and B tiles",
             "alignment or tail masking removes the expected transfer benefit"),
        ),
        "dispatch_validation": (
            ("mm.mmac_fallback", "mmac_fallback", "tail_handling", ("dispatch_predicate", "fallback"),
             "irregular_tail", "dispatch aligned interiors to MMAC and residuals to a verified fallback",
             "any registered shape changes an unexpected device graph"),
        ),
    },
}

# Small menus for the remaining registered families.  They intentionally use
# the same stage protocol as the three deeply studied operators above, so a
# new operator cannot silently fall back to unrestricted source editing.
_MENUS.update({
    "elementwise": {
        "algorithm_structure": (("ew.vector_fused", "vector_fused", "memory_supply", ("algorithm_family",), "all", "fuse contiguous loads and stores when the ABI permits", "the graph remains unchanged or tail masking regresses"),),
        "parallel_mapping": (("ew.wave_mapping", "wave_mapping", "parallelism", ("lane_mapping", "threads"), "all", "map contiguous elements to full waves", "small shapes lose to launch overhead"),),
        "tiling_resource": (("ew.vector_width", "vector_width", "memory_supply", ("vector_width",), "all", "use the widest legal aligned vector", "alignment or register pressure removes the gain"),),
        "memory_pipeline": (("ew.load_pipeline", "load_pipeline", "memory_supply", ("vector_width", "pipeline_depth"), "all", "overlap global loads with stores", "the backend adds barriers or spills"),),
        "dispatch_validation": (("ew.tail_route", "tail_route", "tail_handling", ("dispatch_predicate", "fallback"), "irregular_tail", "preserve a scalar tail-safe route", "the tail output differs from the reference"),),
    },
    "swiglu": {
        "algorithm_structure": (("swiglu.fused", "fused_activation", "fusion", ("algorithm_family",), "all", "keep gate, activation and product in one legal path", "activation order or rounding changes"),),
        "parallel_mapping": (("swiglu.wave_mapping", "wave_mapping", "parallelism", ("lane_mapping", "threads"), "all", "map tokens and hidden elements to full waves", "narrow decode shapes underfill a wave"),),
        "tiling_resource": (("swiglu.vector_width", "vector_width", "memory_supply", ("vector_width",), "all", "coalesce gate and up-projection vectors", "tail masking dominates"),),
        "memory_pipeline": (("swiglu.load_pipeline", "load_pipeline", "memory_supply", ("vector_width", "pipeline_depth"), "all", "reuse the gate/up values before the product", "private lifetime increases registers"),),
        "dispatch_validation": (("swiglu.tail_route", "tail_route", "tail_handling", ("dispatch_predicate", "fallback"), "irregular_tail", "route hidden-size tails to the verified scalar path", "gate/up ordering is not preserved"),),
    },
    "softmax": {
        "algorithm_structure": (("sm.reduction_tree", "reduction_tree", "reduction_structure", ("reduction_structure",), "wide_rows", "share a stable max and sum reduction tree", "max/sum order or numerical stability changes"),),
        "parallel_mapping": (("sm.wave_rows", "wave_rows", "parallelism", ("lane_mapping", "threads", "rows_per_block"), "tall_batch", "assign independent rows to wave groups", "row tails or synchronization dominate"),),
        "tiling_resource": (("sm.fragment_budget", "fragment_budget", "resource_pressure", ("LDS_layout",), "wide_rows", "bound exponent fragments within LDS and register limits", "spills or occupancy regress"),),
        "memory_pipeline": (("sm.exp_reuse", "exp_reuse", "memory_supply", ("exponential_storage", "pipeline_depth"), "wide_rows", "reuse exponentials between sum and output", "extra storage or barriers dominate"),),
        "dispatch_validation": (("sm.tail_route", "tail_route", "tail_handling", ("dispatch_predicate", "fallback"), "irregular_tail", "keep a stable masked tail path", "row sum or max changes"),),
    },
    "rmsnorm": {
        "algorithm_structure": (("rn.wave_reduce", "wave_reduce", "reduction_structure", ("reduction_structure",), "wide_rows", "use one stable wave reduction for square sums", "epsilon or FP32 accumulation changes"),),
        "parallel_mapping": (("rn.row_group", "row_group", "parallelism", ("rows_per_block", "threads"), "tall_batch", "amortize setup across independent rows", "private state or row ownership regresses"),),
        "tiling_resource": (("rn.fragment_budget", "fragment_budget", "resource_pressure", ("LDS_layout",), "wide_rows", "keep partial square sums within the resource budget", "occupancy or spills regress"),),
        "memory_pipeline": (("rn.weight_reuse", "weight_reuse", "memory_supply", ("vector_width", "prefetch"), "wide_rows", "reuse input and weight vectors", "reloads or alignment dominate"),),
        "dispatch_validation": (("rn.tail_route", "tail_route", "tail_handling", ("dispatch_predicate", "fallback"), "irregular_tail", "preserve epsilon and tail semantics", "tail output differs"),),
    },
    "qwen2-rmsnorm-bf16": {
        "algorithm_structure": (("qrn.wave_reduce", "wave_reduce", "reduction_structure", ("reduction_structure",), "wide_rows", "reduce BF16 inputs with FP32 square accumulation", "BF16 rounding or epsilon changes"),),
        "parallel_mapping": (("qrn.row_group", "row_group", "parallelism", ("rows_per_block", "threads"), "tall_batch", "amortize setup across rows", "residual lifetime or row ownership regresses"),),
        "tiling_resource": (("qrn.fragment_budget", "fragment_budget", "resource_pressure", ("LDS_layout",), "wide_rows", "bound private fragments", "spills or occupancy regress"),),
        "memory_pipeline": (("qrn.weight_reuse", "weight_reuse", "memory_supply", ("vector_width", "prefetch"), "wide_rows", "reuse residual and weight vectors", "alignment or rounding changes"),),
        "dispatch_validation": (("qrn.tail_route", "tail_route", "tail_handling", ("dispatch_predicate", "fallback"), "irregular_tail", "preserve BF16 tail rounding", "tail output differs"),),
    },
    "residual-rmsnorm": {
        "algorithm_structure": (("rr.fused_residual", "fused_residual", "fusion", ("algorithm_family",), "all", "fuse residual addition with RMSNorm while preserving rounding boundary", "residual lifetime or output contract changes"),),
        "parallel_mapping": (("rr.row_group", "row_group", "parallelism", ("rows_per_block", "threads"), "tall_batch", "share setup across independent rows", "alias or row ownership fails"),),
        "tiling_resource": (("rr.fragment_budget", "fragment_budget", "resource_pressure", ("LDS_layout",), "wide_rows", "bound residual and square-sum fragments", "spills or occupancy regress"),),
        "memory_pipeline": (("rr.vector_reuse", "vector_reuse", "memory_supply", ("vector_width", "prefetch"), "wide_rows", "reuse residual and weight loads", "reloads or rounding changes"),),
        "dispatch_validation": (("rr.tail_route", "tail_route", "tail_handling", ("dispatch_predicate", "fallback"), "irregular_tail", "retain a tail-safe residual path", "residual alias or tail output fails"),),
    },
    "matmul-bias-silu": {
        "algorithm_structure": (("mmbs.fused_epilogue", "fused_epilogue", "fusion", ("algorithm_family",), "square", "fuse bias and SiLU epilogue only when the contract permits", "epilogue rounding or layout changes"),),
        "parallel_mapping": (("mmbs.wave_tile", "wave_tile", "parallelism", ("lane_mapping", "threads"), "square", "map waves to a stable output tile", "tail coverage or occupancy regresses"),),
        "tiling_resource": (("mmbs.tile_reuse", "tile_reuse", "resource_pressure", ("BM", "BN", "BK"), "square", "select a legal tile within LDS/register budgets", "padding or spills dominate"),),
        "memory_pipeline": (("mmbs.vectorized_tiles", "vectorized_tiles", "memory_supply", ("LDS_layout", "pipeline_depth"), "wide", "overlap aligned tile loads and epilogue", "tail masking or barriers dominate"),),
        "dispatch_validation": (("mmbs.tail_route", "tail_route", "tail_handling", ("dispatch_predicate", "fallback"), "irregular_tail", "route residual tiles to a verified fallback", "bias or SiLU output differs"),),
    },
})


def family_for_task(task_key: str) -> str:
    return _FAMILY_BY_TASK.get(task_key, task_key)


def _shape_classes(shape_policy: Sequence[Mapping[str, Any]] | None) -> dict[str, str]:
    result: dict[str, str] = {}
    for row in shape_policy or ():
        if not isinstance(row, Mapping):
            continue
        shape_id = row.get("shape_id")
        if isinstance(shape_id, str):
            result[shape_id] = str(row.get("shape_class") or "unknown")
    return result


def _matches_shape_class(row: Mapping[str, Any], preferred: str) -> bool:
    """Match a strategy's semantic class against the frozen plan row.

    Hardware guidance exposes coarse ``small/medium/large`` classes, while a
    strategy needs slightly more useful predicates such as ``wide_rows`` or
    ``square``.  Keep these predicates deterministic and derived only from the
    already-frozen shape plan.  They are routing hints, not performance claims.
    """
    if preferred == "all":
        return True
    shape_class = str(row.get("shape_class") or "")
    if shape_class == preferred:
        return True
    if preferred == "irregular_tail":
        tail = row.get("tail")
        return shape_class == preferred or (isinstance(tail, Mapping) and any(bool(v) for v in tail.values()))
    dimensions = row.get("dimensions") if isinstance(row.get("dimensions"), Mapping) else {}
    rows = dimensions.get("rows", dimensions.get("M"))
    width = dimensions.get("width", dimensions.get("N"))
    m = dimensions.get("M")
    n = dimensions.get("N")
    try:
        rows = float(rows) if rows is not None else None
        width = float(width) if width is not None else None
        m = float(m) if m is not None else None
        n = float(n) if n is not None else None
    except (TypeError, ValueError):
        rows = width = m = n = None
    if preferred == "wide_rows":
        return width is not None and (width >= 1024 or shape_class == "large")
    if preferred == "balanced_rows":
        return width is not None and 256 <= width <= 4096 and shape_class != "irregular_tail"
    if preferred == "tall_batch":
        return rows is not None and rows >= 128
    if preferred == "square":
        return m is not None and n is not None and m == n
    if preferred == "rectangular":
        return m is not None and n is not None and m != n and shape_class != "irregular_tail"
    if preferred == "wide":
        return m is not None and n is not None and (n >= 2 * max(1.0, m) or n >= 2048)
    return shape_class == preferred


def build_strategy_space(task_key: str, stage: str, *, shape_policy: Sequence[Mapping[str, Any]] = (),
                         hardware_route: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the small strategy menu shown to a model for one campaign round."""
    family = family_for_task(task_key)
    entries = _MENUS.get(family, {}).get(stage, ())
    classes = _shape_classes(shape_policy)
    allowed_mechanisms = set((hardware_route or {}).get("allowed_mechanisms", ()))
    strategies = []
    for ident, name, mechanism, axes, shape_class, goal, falsifier in entries:
        if allowed_mechanisms and mechanism not in allowed_mechanisms:
            continue
        available_shape_ids = [key for key, value in classes.items()
                               if _matches_shape_class(
                                   next(row for row in (shape_policy or ())
                                        if row.get("shape_id") == key), shape_class)]
        # A strategy with no applicable registered shape is not a legal choice
        # for this round.  Keeping it in the prompt invites an empty or unsafe
        # dispatch and defeats shape-specific search.
        if classes and not available_shape_ids:
            continue
        strategies.append({
            "id": ident,
            "family": name,
            "mechanism": mechanism,
            "allowed_axes": list(axes),
            "preferred_shape_class": shape_class,
            "available_shape_ids": available_shape_ids,
            "goal": goal,
            "falsifier": falsifier,
            "selection": "choose one strategy_id and one affected shape group",
        })
    if not strategies:
        strategies = [{
            "id": f"{family}.measurement",
            "family": "measurement_only",
            "mechanism": "measurement",
            "allowed_axes": ["measurement"],
            "preferred_shape_class": "all",
            "available_shape_ids": list(classes),
            "goal": "collect missing device evidence before a source rewrite",
            "falsifier": "the required field remains unavailable after the diagnostic run",
            "selection": "do not claim a performance gain from this route",
        }]
    return {
        "version": VERSION,
        "task_key": task_key,
        "operator_family": family,
        "stage": stage,
        "shape_classes": classes,
        "strategies": strategies,
        "rules": [
            "select exactly one strategy_id",
            "affected shapes must be a subset of available_shape_ids when the class is present",
            "the selected mechanism and single_change axis must match the strategy",
            "a same-card complete-call pair decides the outcome",
        ],
    }


def strategy_by_id(space: Mapping[str, Any], strategy_id: str) -> Mapping[str, Any] | None:
    for row in space.get("strategies", ()):
        if isinstance(row, Mapping) and row.get("id") == strategy_id:
            return row
    return None


def validate_strategy_decision(decision: Mapping[str, Any], space: Mapping[str, Any],
                              *, shape_ids: Sequence[str]) -> None:
    """Validate the strategy fields after the generic hardware checks."""
    strategy_id = decision.get("strategy_id")
    if not isinstance(strategy_id, str):
        raise ValueError("patch must select one strategy_id from strategy_space")
    strategy = strategy_by_id(space, strategy_id)
    if strategy is None:
        raise ValueError("strategy_id is not registered in strategy_space")
    selected = decision.get("shape_ids")
    if not isinstance(selected, list) or not selected:
        raise ValueError("strategy decision requires shape_ids")
    if len(selected) != len(set(selected)):
        raise ValueError("strategy decision shape_ids must be unique")
    registered = set(shape_ids)
    if registered and not set(selected).issubset(registered):
        raise ValueError("strategy decision references an unregistered shape")
    allowed_shapes = set(strategy.get("available_shape_ids", ()))
    if allowed_shapes and not set(selected).issubset(allowed_shapes):
        raise ValueError("strategy is not applicable to every affected shape")
    mechanism = decision.get("mechanism")
    if mechanism != strategy.get("mechanism"):
        raise ValueError("strategy mechanism does not match the selected hardware mechanism")
    change = decision.get("hardware_plan", {}).get("single_change", {})
    axis = change.get("axis") if isinstance(change, Mapping) else None
    if axis not in strategy.get("allowed_axes", ()):
        raise ValueError("strategy does not allow the selected parameter axis")

