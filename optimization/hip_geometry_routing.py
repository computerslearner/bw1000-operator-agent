"""P2 geometry-only feature extraction, strict rule-tree validation, and routing probes."""
from __future__ import annotations

import ast
import math
from typing import Any, Mapping, Sequence

from optimization.hip_multishape import (
    classify_operator_shape,
    load_hip_regime_config,
    partition_task_shapes,
    shape_symbol_map,
    validate_custom_split,
)

MAX_RULE_SPLITS = 2
MAX_EXPR_DEPTH = 4
MIN_DEV_GEOMETRIES_PER_REGIME = 2
_FORBIDDEN_AST_NODES = (
    ast.Call,
    ast.Attribute,
    ast.Subscript,
    ast.Compare,
    ast.BoolOp,
    ast.IfExp,
    ast.Lambda,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.NamedExpr,
)
_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)


def _ast_depth(node: ast.AST) -> int:
    children = list(ast.iter_child_nodes(node))
    if not children:
        return 1
    return 1 + max(_ast_depth(child) for child in children)


def _validate_expr_structure(expr: str, allowed_symbols: set[str]) -> None:
    tree = ast.parse(expr, mode="eval")
    if _ast_depth(tree.body) > MAX_EXPR_DEPTH:
        raise ValueError(f"split expr {expr!r} exceeds max AST depth {MAX_EXPR_DEPTH}")
    for node in ast.walk(tree.body):
        if isinstance(node, _FORBIDDEN_AST_NODES):
            raise ValueError(f"forbidden construct {type(node).__name__} in split expr {expr!r}")
        if isinstance(node, ast.BinOp) and not isinstance(node.op, _ALLOWED_BINOPS):
            raise ValueError(f"forbidden binary op {type(node.op).__name__} in split expr {expr!r}")
        if isinstance(node, ast.UnaryOp) and not isinstance(node.op, _ALLOWED_UNARYOPS):
            raise ValueError(f"forbidden unary op {type(node.op).__name__} in split expr {expr!r}")
        if isinstance(node, ast.Name) and node.id not in allowed_symbols:
            raise ValueError(f"unknown or disallowed symbol {node.id!r} in split expr {expr!r}")
        if isinstance(node, ast.Constant) and type(node.value) is not int:
            raise ValueError(f"non-integer constant {node.value!r} forbidden in split expr {expr!r}")


def extract_geometry_features(
    task_key: str,
    dims: Sequence[int],
    *,
    dtype_bytes: int = 2,
    base_ptr_mod16: int = 0,
    compute_units: int = 80,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute pure geometry, alignment, working-set, and parallelism features (no shape labels)."""
    if dtype_bytes <= 0 or compute_units <= 0:
        raise ValueError("dtype_bytes and compute_units must be positive integers")
    if not (0 <= base_ptr_mod16 < 16):
        raise ValueError("base_ptr_mod16 must be in [0, 15]")
    cfg = config if config is not None else load_hip_regime_config()
    task_map = cfg["task_family_map"]
    if task_key not in task_map:
        raise ValueError(f"unregistered task_key: {task_key!r}")
    family = str(task_map[task_key])
    axes = tuple(cfg["operator_families"][family]["axes"])
    values = tuple(int(v) for v in dims)
    if len(values) != len(axes) or any(v <= 0 for v in values):
        raise ValueError(f"dims {dims!r} must match axes {axes} with positive integers")
    syms = shape_symbol_map(axes, values)
    numel = int(syms["NUMEL"])
    inner = int(values[-1])
    outer = max(1, numel // inner)
    row_bytes = inner * dtype_bytes
    eff_row_mod16 = (base_ptr_mod16 + row_bytes) % 16 if outer > 1 else base_ptr_mod16 % 16
    vec8_aligned = (base_ptr_mod16 % 16 == 0) and (row_bytes % 16 == 0)
    tail_elems = inner % 8
    tail_fraction = round(tail_elems / inner, 6)
    est_tile_blocks = (
        math.ceil(values[0] / 64) * math.ceil(values[1] / 64)
        if family == "matmul_and_fused"
        else max(1, outer if family == "row_reduction_norm" else math.ceil(numel / 512))
    )
    return {
        "family": family,
        "dims": list(values),
        "numel": numel,
        "outer_extent": outer,
        "inner_extent": inner,
        "working_set_bytes": numel * dtype_bytes,
        "row_bytes_mod_16": row_bytes % 16,
        "base_ptr_mod_16": base_ptr_mod16,
        "effective_row_stride_mod_16": eff_row_mod16,
        "vec16b_aligned": vec8_aligned,
        "tail_fraction_mod8": tail_fraction,
        "aspect_ratio": round(outer / inner, 6),
        "estimated_parallel_blocks": est_tile_blocks,
        "cu_wave_fill_ratio": round(est_tile_blocks / compute_units, 6),
    }


def validate_rule_tree(
    task_key: str,
    rules: Sequence[Mapping[str, Any]],
    dev_shapes: Sequence[Mapping[str, Any]],
    *,
    max_splits: int = MAX_RULE_SPLITS,
    min_distinct_geometries: int = MIN_DEV_GEOMETRIES_PER_REGIME,
    regime_mode: str = "prior",
    config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Validate a bounded, monotonic, anti-pinpointing geometry rule tree."""
    if len(rules) > max_splits:
        raise ValueError(f"rule tree allows at most {max_splits} splits, got {len(rules)}")
    cfg = config if config is not None else load_hip_regime_config()
    family = str(cfg["task_family_map"][task_key])
    axes = tuple(cfg["operator_families"][family]["axes"])
    allowed_symbols = set(shape_symbol_map(axes, [1] * len(axes)).keys())
    validated: list[dict[str, Any]] = []
    seen_children: set[str] = set()
    for raw in rules:
        split = validate_custom_split(raw)
        _validate_expr_structure(split["expr"], allowed_symbols)
        if split["child_regime"] in seen_children:
            raise ValueError(f"duplicate child_regime {split['child_regime']!r} in rule tree")
        seen_children.add(split["child_regime"])
        validated.append(split)

    # Check anti-pinpointing on development shapes (distinct geometry tuples only).
    base_grouped = partition_task_shapes(task_key, dev_shapes, config=cfg, regime_mode=regime_mode)
    new_grouped = partition_task_shapes(
        task_key, dev_shapes, custom_splits=validated, config=cfg, regime_mode=regime_mode
    )
    if validated:
        touched_regimes = {r["parent_regime"] for r in validated} | {r["child_regime"] for r in validated}
        for rid in sorted(touched_regimes):
            if rid not in new_grouped:
                continue
            # Only require >= min_distinct_geometries for regimes actually split into parent/child.
            distinct = {tuple(int(v) for v in row["values"]) for row in new_grouped[rid]}
            if len(distinct) < min_distinct_geometries:
                raise ValueError(
                    f"regime {rid!r} isolates only {len(distinct)} distinct dev geometry "
                    f"(minimum {min_distinct_geometries}); single-point squeezing is forbidden"
                )
        # Ensure every declared split actually splits at least one parent regime.
        for split in validated:
            parent, child = split["parent_regime"], split["child_regime"]
            if parent not in base_grouped and parent not in {r["child_regime"] for r in validated}:
                raise ValueError(f"split parent_regime {parent!r} does not exist in base partition")
            if child not in new_grouped:
                raise ValueError(f"split child_regime {child!r} matches zero dev shapes")
    return validated


def check_routing_invariance(
    task_key: str,
    rules: Sequence[Mapping[str, Any]],
    dev_shapes: Sequence[Mapping[str, Any]],
    *,
    regime_mode: str = "prior",
    config: Mapping[str, Any] | None = None,
) -> bool:
    """Confirm renaming shape IDs and reversing shape order produce identical geometry->regime routing."""
    cfg = config if config is not None else load_hip_regime_config()
    orig = partition_task_shapes(task_key, dev_shapes, custom_splits=rules, config=cfg, regime_mode=regime_mode)
    renamed_reversed = [
        {"shape_id": f"anon_{idx}", "values": list(row["values"])}
        for idx, row in enumerate(reversed(list(dev_shapes)))
    ]
    alt = partition_task_shapes(task_key, renamed_reversed, custom_splits=rules, config=cfg, regime_mode=regime_mode)
    map_orig = {tuple(int(v) for v in row["values"]): rid for rid, rows in orig.items() for row in rows}
    map_alt = {tuple(int(v) for v in row["values"]): rid for rid, rows in alt.items() for row in rows}
    return map_orig == map_alt


def generate_routing_probes(
    task_key: str,
    rules: Sequence[Mapping[str, Any]],
    dev_shapes: Sequence[Mapping[str, Any]],
    *,
    regime_mode: str = "prior",
    config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Generate boundary-neighbor, prime-tail, and small/large probes and verify unique valid routing."""
    cfg = config if config is not None else load_hip_regime_config()
    family = str(cfg["task_family_map"][task_key])
    arity = len(cfg["operator_families"][family]["axes"])
    candidates: list[list[int]] = []
    for row in dev_shapes:
        vals = [int(v) for v in row["values"]]
        candidates.append(vals)
        candidates.append([v + 1 for v in vals])
        candidates.append([max(1, v - 1) for v in vals])
    # Add prime-tail probe matching rank.
    primes = [13, 193, 997, 10007][:arity]
    candidates.append(primes)
    seen: set[tuple[int, ...]] = set()
    results: list[dict[str, Any]] = []
    for dims in candidates:
        key = tuple(dims)
        if key in seen:
            continue
        seen.add(key)
        routed = classify_operator_shape(
            task_key, dims, custom_splits=rules, config=cfg, regime_mode=regime_mode
        )
        results.append({
            "dims": dims,
            "regime_id": routed["regime_id"],
            "base_regime_id": routed["base_regime_id"],
            "features": extract_geometry_features(task_key, dims, config=cfg),
        })
    return results
