"""Week 5 ReduceSum structural proposal validator and compiled-artifact deduplicator."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from typing import Any, Mapping

VALID_MECHANISM_FAMILIES = {
    "multi_block_split",
    "register_wave_shuffle",
    "vectorized_load_aligned",
    "hybrid_structural",
}

TEST_SHAPE_CONSTANTS = {33, 64, 128, 256, 1003, 1024, 4097, 16384}

DISALLOWED_TORCH_ATTRS = {
    "sum", "nansum", "mean", "std", "var", "amax", "amin", "max", "min",
    "matmul", "mm", "bmm", "addmm", "einsum", "linalg", "ops",
}


def _strip_docstrings_and_normalize_hyperparams(tree: ast.AST) -> ast.AST:
    """Return a copy of AST with docstrings removed and build(block, threads) defaults normalized."""
    cloned = copy.deepcopy(tree)

    class _Normalizer(ast.NodeTransformer):
        def _strip_doc(self, body: list[ast.stmt]) -> list[ast.stmt]:
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                return body[1:]
            return body

        def visit_Module(self, node: ast.Module) -> ast.AST:
            node.body = self._strip_doc(node.body)
            return self.generic_visit(node)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
            node.body = self._strip_doc(node.body)
            if node.name == "build":
                for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
                    if arg.arg in ("block", "threads") and isinstance(default, ast.Constant) and isinstance(default.value, int):
                        default.value = 0
                pos_defaults = node.args.defaults
                if pos_defaults:
                    offset = len(node.args.args) - len(pos_defaults)
                    for i, default in enumerate(pos_defaults):
                        arg = node.args.args[offset + i]
                        if arg.arg in ("block", "threads") and isinstance(default, ast.Constant) and isinstance(default.value, int):
                            default.value = 0
            return self.generic_visit(node)

    return _Normalizer().visit(cloned)


def _is_thread_or_block_only_change(parent_tree: ast.AST, cand_tree: ast.AST) -> bool:
    p_dump = ast.dump(_strip_docstrings_and_normalize_hyperparams(parent_tree), include_attributes=False)
    c_dump = ast.dump(_strip_docstrings_and_normalize_hyperparams(cand_tree), include_attributes=False)
    return p_dump == c_dump


def _check_ast_safety(tree: ast.AST) -> list[str]:
    errors: list[str] = []
    shape_params = {"m", "n", "M", "N"}

    # 1) Disallowed library fallback & exact test-shape hardcoding
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            for sub in ast.walk(node.test):
                if isinstance(sub, ast.Compare):
                    operands = [sub.left, *sub.comparators]
                    names = {op.id for op in operands if isinstance(op, ast.Name)}
                    consts = {
                        op.value for op in operands
                        if isinstance(op, ast.Constant) and isinstance(op.value, int) and not isinstance(op.value, bool)
                    }
                    hit_names = names & shape_params
                    hit_consts = consts & TEST_SHAPE_CONSTANTS
                    if hit_names and hit_consts:
                        errors.append(
                            f"shape_hardcoding at line {sub.lineno}: branching on {sorted(hit_names)} against test constant {sorted(hit_consts)}"
                        )
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "torch":
            if node.attr in DISALLOWED_TORCH_ATTRS:
                errors.append(f"library_fallback at line {node.lineno}: torch.{node.attr} is forbidden")
        if isinstance(node, ast.ImportFrom) and node.module and (
            node.module.startswith("torch.nn") or node.module.startswith("torch._VF")
        ):
            errors.append(f"disallowed_import at line {node.lineno}: {node.module}")

    # 2) Parameter shadowing inside nested kernel functions / T.Kernel blocks
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "build":
            outer_params = {a.arg for a in node.args.args + node.args.kwonlyargs}
            protected = outer_params & {"threads", "block", "m", "n"}
            for sub in ast.walk(node):
                if isinstance(sub, ast.With):
                    for item in sub.items:
                        ctx = item.context_expr
                        if (
                            isinstance(ctx, ast.Call)
                            and isinstance(ctx.func, ast.Attribute)
                            and ctx.func.attr == "Kernel"
                        ):
                            for stmt in ast.walk(sub):
                                if isinstance(stmt, ast.Assign):
                                    for tgt in stmt.targets:
                                        if isinstance(tgt, ast.Name) and tgt.id in protected:
                                            errors.append(
                                                f"parameter_shadowing at line {stmt.lineno}: '{tgt.id}' shadows launch/shape parameter"
                                            )

    # 3) Multi-lane write to same constant slot inside T.Parallel
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
            fn = node.iter.func
            if isinstance(fn, ast.Attribute) and fn.attr == "Parallel":
                loop_vars: set[str] = set()
                for t in ast.walk(node.target):
                    if isinstance(t, ast.Name):
                        loop_vars.add(t.id)
                for stmt in ast.walk(node):
                    target = None
                    if isinstance(stmt, ast.AugAssign):
                        target = stmt.target
                    elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                        target = stmt.targets[0]
                    if isinstance(target, ast.Subscript):
                        slice_names = {n.id for n in ast.walk(target.slice) if isinstance(n, ast.Name)}
                        if not (slice_names & loop_vars):
                            if isinstance(target.slice, ast.Constant):
                                errors.append(
                                    f"multi_lane_same_slot_write at line {stmt.lineno}: T.Parallel lanes write constant slot [{target.slice.value}]"
                                )

    # 4) Tail column guard check (must retain at least one `< n` or `<= n - 1` guard)
    has_tail_guard = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            ops = node.ops
            comps = node.comparators
            for op, comp in zip(ops, comps):
                if isinstance(op, (ast.Lt, ast.LtE)):
                    comp_names = {x.id for x in ast.walk(comp) if isinstance(x, ast.Name)}
                    if comp_names & {"n", "N", "cols"}:
                        has_tail_guard = True
                        break
            if has_tail_guard:
                break
    if not has_tail_guard:
        errors.append("missing_tail_guard: candidate must include explicit column upper-bound check (< n) for non-divisible widths like 4097")

    return errors


def validate_week5_proposal(
    parent_source: str,
    candidate_source: str,
    proposal: Mapping[str, Any],
    registered_evidence_ids: set[str],
) -> tuple[bool, list[str], dict[str, Any]]:
    errors: list[str] = []
    if not isinstance(proposal, Mapping):
        return False, ["proposal must be a mapping"], {}

    ev_ids = proposal.get("parent_evidence_ids")
    if not isinstance(ev_ids, list) or not ev_ids or not all(isinstance(x, str) and x.strip() for x in ev_ids):
        errors.append("parent_evidence_ids must be a non-empty list of registered evidence IDs")
    else:
        unknown = [x for x in ev_ids if x not in registered_evidence_ids]
        if unknown:
            errors.append(f"unknown parent_evidence_ids: {unknown}")

    for field in ("bottleneck_hypothesis", "expected_metric_change", "falsification"):
        val = proposal.get(field)
        if not isinstance(val, str) or len(val.strip()) < 8:
            errors.append(f"missing or too-short required field '{field}'")

    mech = proposal.get("mechanism_family")
    if mech not in VALID_MECHANISM_FAMILIES:
        errors.append(f"mechanism_family must be one of {sorted(VALID_MECHANISM_FAMILIES)}, got {mech!r}")

    try:
        parent_tree = ast.parse(parent_source, filename="parent.py")
    except SyntaxError as exc:
        return False, [f"parent syntax error: {exc}"], {}

    try:
        cand_tree = ast.parse(candidate_source, filename="candidate.py")
    except SyntaxError as exc:
        errors.append(f"candidate syntax error: {exc}")
        return False, errors, {}

    if not any(isinstance(n, ast.FunctionDef) and n.name == "build" for n in cand_tree.body):
        errors.append("candidate must define top-level function build(m, n, *, block=..., threads=...)")

    structural_change = not _is_thread_or_block_only_change(parent_tree, cand_tree)
    if not structural_change:
        errors.append(
            "thread_or_block_only_change: changing only threads/block defaults does not satisfy Week 5 structural optimization (must change data movement, reduction hierarchy, or parallel mapping)"
        )

    errors.extend(_check_ast_safety(cand_tree))

    info = {
        "structural_change_detected": structural_change,
        "mechanism_family": mech,
        "parent_evidence_ids": ev_ids if isinstance(ev_ids, list) else [],
        "source_sha256": hashlib.sha256(candidate_source.encode("utf-8")).hexdigest(),
    }
    return (len(errors) == 0), errors, info


def compute_compiled_fingerprint(
    hip_source: str,
    launch_params: Mapping[str, Any],
    candidate_source: str,
) -> dict[str, str]:
    """Compute source, HIP device-code, and launch-parameter hashes for deduplication."""
    norm_hip = "\n".join(line.rstrip() for line in (hip_source or "").splitlines()).strip()
    device_sha = hashlib.sha256(norm_hip.encode("utf-8")).hexdigest()
    launch_blob = json.dumps(launch_params, sort_keys=True, ensure_ascii=False)
    launch_sha = hashlib.sha256(launch_blob.encode("utf-8")).hexdigest()
    src_sha = hashlib.sha256(candidate_source.encode("utf-8")).hexdigest()
    combined = hashlib.sha256(f"{device_sha}:{launch_sha}".encode("utf-8")).hexdigest()
    return {
        "device_code_sha256": device_sha,
        "launch_sha256": launch_sha,
        "source_sha256": src_sha,
        "combined_device_key": combined,
    }
