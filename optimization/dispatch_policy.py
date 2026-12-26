"""Validated shape-to-variant dispatch for v2 candidates."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Mapping, Sequence

from optimization.resource_model import matmul_dispatch_plan, row_dispatch_plan


def build_dispatch_table(shapes: Sequence[Mapping[str, Any]], variants: Mapping[str, str], *, fallback: str) -> dict[str, Any]:
    rows = []
    seen = set()
    for shape in shapes:
        shape_id = shape.get("shape_id")
        if not isinstance(shape_id, str) or shape_id in seen:
            raise ValueError("dispatch shape ids must be unique strings")
        seen.add(shape_id)
        variant = variants.get(shape_id, fallback)
        if not isinstance(variant, str) or not variant:
            raise ValueError(f"missing dispatch variant for {shape_id}")
        rows.append({
            "shape_id": shape_id, "bucket": shape.get("bucket"),
            "variant": variant, "predicate": {"shape_id": shape_id},
            "fallback": fallback,
        })
    if not rows:
        raise ValueError("dispatch table must contain at least one shape")
    return {"version": "shape-dispatch-v2", "rows": rows, "fallback": fallback}


def validate_dispatch_table(table: Mapping[str, Any], shape_ids: Sequence[str]) -> None:
    if table.get("version") != "shape-dispatch-v2":
        raise ValueError("unsupported dispatch table version")
    rows = table.get("rows")
    expected = set(shape_ids)
    actual = {row.get("shape_id") for row in rows} if isinstance(rows, list) else set()
    if actual != expected or len(actual) != len(shape_ids) or len(rows) != len(shape_ids):
        raise ValueError("dispatch table must cover each registered shape exactly once")
    if not isinstance(table.get("fallback"), str) or not table["fallback"]:
        raise ValueError("dispatch fallback is required")
    for row in rows:
        if not isinstance(row.get("variant"), str) or not row["variant"]:
            raise ValueError("dispatch rows need a variant")
        if row.get("fallback") != table["fallback"]:
            raise ValueError("dispatch row fallback differs from table fallback")


def select_variant(table: Mapping[str, Any], shape_id: str) -> str:
    validate_dispatch_table(table, [row["shape_id"] for row in table["rows"]])
    for row in table["rows"]:
        if row["shape_id"] == shape_id:
            return row["variant"]
    return table["fallback"]


def build_matmul_dispatch_table(shapes: Sequence[Mapping[str, Any]],
                                snapshot: Mapping[str, Any] | None = None,
                                *, fallback: str = "parent_tail_safe") -> dict[str, Any]:
    """Build a reviewable MatMul family table from geometry and BW1000 limits."""
    variants = {}
    plans = {}
    for shape in shapes:
        shape_id = shape.get("shape_id")
        if not isinstance(shape_id, str):
            raise ValueError("MatMul dispatch requires shape_id")
        plan = matmul_dispatch_plan(shape, snapshot)
        family = plan["family"]
        variants[shape_id] = {
            "small": "small_low_overhead",
            "irregular_tail": "tail_safe",
            "wide": "wide_mmac",
            "tall": "tall_mmac",
            "square": "square_mmac",
            "rectangular": "rectangular_mmac",
        }[family]
        plans[shape_id] = plan
    table = build_dispatch_table(shapes, variants, fallback=fallback)
    for row in table["rows"]:
        row["family"] = plans[row["shape_id"]]["family"]
        row["resource_plan"] = plans[row["shape_id"]]
    table["operator"] = "matmul"
    table["resource_source"] = "prediction"
    return table


def build_row_dispatch_table(shapes: Sequence[Mapping[str, Any]],
                             snapshot: Mapping[str, Any] | None = None,
                             *, fallback: str = "parent_tail_safe",
                             operator: str = "row_operator") -> dict[str, Any]:
    """Build a shape-aware table for reductions and normalization operators."""
    variants = {}
    plans = {}
    for shape in shapes:
        shape_id = shape.get("shape_id")
        if not isinstance(shape_id, str):
            raise ValueError("row dispatch requires shape_id")
        plan = row_dispatch_plan(shape, snapshot)
        plans[shape_id] = plan
        variants[shape_id] = {
            "small_decode": "small_low_overhead",
            "irregular_tail": "tail_safe",
            "wide_rows": "wide_vector_row",
            "tall_batch": "grouped_rows",
            "balanced_rows": "balanced_wave_row",
        }[plan["family"]]
    table = build_dispatch_table(shapes, variants, fallback=fallback)
    for row in table["rows"]:
        row["family"] = plans[row["shape_id"]]["family"]
        row["resource_plan"] = plans[row["shape_id"]]
    table["operator"] = operator
    table["resource_source"] = "prediction"
    return table


def audit_matmul_source_dispatch(source: str | Path) -> dict[str, Any]:
    """Audit the common failure where a shape override is later overwritten.

    This is a static source audit. It does not claim that the compiled device
    path matches the source. The evaluator must still inspect the device
    package and measured launch. The audit intentionally focuses on the
    `_pick_tile` convention used by the generated MatMul candidates.
    """
    path = None
    if isinstance(source, Path):
        path = source if source.is_file() else None
    elif isinstance(source, str) and "\n" not in source and len(source) < 1024:
        candidate = Path(source)
        path = candidate if candidate.is_file() else None
    text = path.read_text(encoding="utf-8") if path else str(source)
    tree = ast.parse(text)
    picker = next((node for node in ast.walk(tree)
                   if isinstance(node, ast.FunctionDef) and node.name == "_pick_tile"), None)
    source_label = str(path) if path else "<inline>"
    if picker is None:
        return {"status": "missing", "function": "_pick_tile", "source": source_label}

    def assigns_tile(node: ast.AST) -> bool:
        def target_names(target: ast.AST) -> set[str]:
            if isinstance(target, ast.Name):
                return {target.id}
            if isinstance(target, (ast.Tuple, ast.List)):
                names: set[str] = set()
                for child in target.elts:
                    names.update(target_names(child))
                return names
            return set()

        for item in ast.walk(node):
            if isinstance(item, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = []
                if isinstance(item, ast.Assign):
                    targets = item.targets
                else:
                    targets = [item.target]
                names = set().union(*(target_names(target) for target in targets))
                if names & {"block_m", "block_n", "block_k"}:
                    return True
        return False

    def test_text(node: ast.If) -> str:
        return ast.unparse(node.test)

    generic = []
    shape = []
    for node in ast.walk(picker):
        if not isinstance(node, ast.If) or not assigns_tile(node):
            continue
        text_test = test_text(node)
        if "threads" in text_test:
            generic.append({"lineno": node.lineno, "test": text_test})
        if all(token in text_test for token in ("M", "N", "K")):
            shape.append({"lineno": node.lineno, "test": text_test})

    generic_line = max((row["lineno"] for row in generic), default=None)
    shape_lines_after_generic = [row for row in shape if generic_line is not None and row["lineno"] > generic_line]
    return {
        "status": "ok" if generic and shape else "incomplete",
        "function": "_pick_tile",
        "generic_tile_branches": generic,
        "shape_tile_branches": shape,
        "generic_last_line": generic_line,
        "shape_override_after_generic": bool(shape_lines_after_generic),
        "decision": "shape_override_is_ordered_after_generic_defaults" if shape_lines_after_generic else "verify_shape_override_order_or_use_parent_fallback",
        "source": source_label,
    }
