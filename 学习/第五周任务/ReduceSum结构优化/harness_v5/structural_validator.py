"""Week 5 ReduceSum structural proposal validator and compiled-artifact deduplicator."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
from typing import Any, Mapping

VALID_MECHANISM_FAMILIES = {
    "multi_block_split",
    "multi_row_block",
    "register_wave_shuffle",
    "vectorized_load_aligned",
    "hybrid_structural",
    "mmac_pipeline",
    "mmac_lds_layout",
    "mmac_shape_dispatch",
    "mmac_k_tail",
    "mmac_split_k",
    "mmac_tile_and_warp",
}

TEST_SHAPE_CONSTANTS = {33, 64, 128, 256, 1003, 1024, 2048, 4097, 16384, 16387, 270, 530, 1040}
ODD_TEST_SHAPE_CONSTANTS = {33, 1003, 4097, 16387, 270, 530, 1040}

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


def _check_ast_safety(tree: ast.AST, *, require_tail_guard: bool = True) -> list[str]:
    errors: list[str] = []
    shape_params = {"m", "n", "M", "N"}

    # 0) Forbid `from __future__ import annotations` (breaks TileLang eager T.Tensor annotations)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            if any(alias.name == "annotations" for alias in node.names):
                errors.append(
                    f"future_annotations_forbidden at line {node.lineno}: remove 'from __future__ import annotations' because TileLang eager builder rejects postponed T.Tensor annotations"
                )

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
                    is_eq = any(isinstance(op, (ast.Eq, ast.NotEq)) for op in sub.ops)
                    hit_consts = (consts & TEST_SHAPE_CONSTANTS) if is_eq else (consts & ODD_TEST_SHAPE_CONSTANTS)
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

    # 3) Multi-lane same-slot write & missing parallel loop var inside T.Parallel
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
            fn = node.iter.func
            if isinstance(fn, ast.Attribute) and fn.attr == "Parallel":
                loop_vars: list[str] = []
                for t in ast.walk(node.target):
                    if isinstance(t, ast.Name):
                        loop_vars.append(t.id)
                loop_set = set(loop_vars)
                # Track local aliases derived from parallel loop variables (e.g., gm = bm * tile_m + i)
                var_deps: dict[str, set[str]] = {v: {v} for v in loop_vars}
                for stmt in ast.walk(node):
                    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                        rhs_names = {n.id for n in ast.walk(stmt.value) if isinstance(n, ast.Name)}
                        deps: set[str] = set()
                        for rn in rhs_names:
                            deps |= var_deps.get(rn, set())
                        if deps:
                            var_deps[stmt.targets[0].id] = deps
                for stmt in ast.walk(node):
                    target = None
                    if isinstance(stmt, ast.AugAssign):
                        target = stmt.target
                    elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                        target = stmt.targets[0]
                    if isinstance(target, ast.Subscript):
                        slice_names = {n.id for n in ast.walk(target.slice) if isinstance(n, ast.Name)}
                        covered: set[str] = set()
                        for sn in slice_names:
                            covered |= var_deps.get(sn, set())
                        if isinstance(target.slice, ast.Constant):
                            errors.append(
                                f"multi_lane_same_slot_write at line {stmt.lineno}: T.Parallel lanes write constant slot [{target.slice.value}]"
                            )
                        elif loop_set and not loop_set.issubset(covered):
                            missing = sorted(loop_set - covered)
                            errors.append(
                                f"parallel_missing_loop_var at line {stmt.lineno}: subscript inside T.Parallel({', '.join(loop_vars)}) omits loop variable(s) {missing}, causing multi-lane race/overwrite"
                            )

    # 4) T.reduce_sum static 2D -> 1D(1,) shape mismatch check
    buf_shapes: dict[str, tuple[int, tuple[int | None, ...]]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            val = node.value
            if isinstance(val, ast.Call) and isinstance(val.func, ast.Attribute) and val.func.attr in ("alloc_fragment", "alloc_shared"):
                if val.args and isinstance(val.args[0], ast.Tuple):
                    dims = tuple(
                        e.value if isinstance(e, ast.Constant) and isinstance(e.value, int) else None
                        for e in val.args[0].elts
                    )
                    buf_shapes[node.targets[0].id] = (len(dims), dims)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "reduce_sum":
            if len(node.args) >= 2 and isinstance(node.args[0], ast.Name) and isinstance(node.args[1], ast.Name):
                src_info = buf_shapes.get(node.args[0].id)
                dst_info = buf_shapes.get(node.args[1].id)
                if src_info and dst_info:
                    src_ndim, src_dims = src_info
                    dst_ndim, dst_dims = dst_info
                    if src_ndim == 2 and dst_ndim == 1 and dst_dims == (1,) and (src_dims[0] != 1 and src_dims[1] != 1):
                        errors.append(
                            f"reduce_sum_shape_mismatch at line {node.lineno}: T.reduce_sum({node.args[0].id}, {node.args[1].id}) reduces 2D buffer into (1,); reduce along one dim into a 1D intermediate first, or keep a 1D fragment"
                        )

    # 5) Tail column guard check (for ReduceSum; supports both TileLang AST and inline HIP C++)
    if require_tail_guard:
        has_tail_guard = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                for op, comp in zip(node.ops, node.comparators):
                    if isinstance(op, (ast.Lt, ast.LtE)):
                        comp_names = {x.id for x in ast.walk(comp) if isinstance(x, ast.Name)}
                        if comp_names & {"n", "N", "cols"}:
                            has_tail_guard = True
                            break
                if has_tail_guard:
                    break
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if "__global__" in node.value and re.search(r"\b(?:tail_idx|col)\s*<\s*n\b", node.value):
                    has_tail_guard = True
                    break
        if not has_tail_guard:
            errors.append("missing_tail_guard: candidate must include explicit column upper-bound check (< n) for non-divisible widths like 4097")

    return errors


def validate_week5_proposal(
    parent_source: str,
    candidate_source: str,
    proposal: Mapping[str, Any],
    registered_evidence_ids: set[str],
    *,
    pure_tilelang: bool = False,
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
    if pure_tilelang:
        from opt_engine.pure_source_helpers import check_pure_tilelang_boundary
        errors.extend(check_pure_tilelang_boundary(candidate_source))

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


def audit_compiled_hip(hip_source: str, *, claimed_mechanism: str | None = None) -> dict[str, Any]:
    """Audit generated HIP source for real vector loads, AllReduce/sync counts, and MMAC calls."""
    text = hip_source or ""
    allreduce_count = len(re.findall(r"tl::AllReduce\b", text))
    syncthreads_count = len(re.findall(r"\b__syncthreads\s*\(", text))
    wave_shfl_count = len(re.findall(r"\b__shfl_xor\b", text))
    mmac_call_count = len(re.findall(r"(?:__builtin_(?:hcu|amdgcn)_mmac_[A-Za-z0-9_]+|\bv_mmac_[A-Za-z0-9_]+|tl::gemm\w*)", text))

    # Count genuine global vector loads (reading X/A/B/aligned_ptr via float2/float4/int2/int4/uint4 pointer cast),
    # explicitly excluding local fragment clears like `*(float2*)(pa + 0) = make_float2(...)`.
    global_vec_load_count = 0
    for line in text.splitlines():
        if "make_float2" in line or "make_float4" in line:
            continue
        if re.search(r"=\s*\*?\s*\(\s*(?:const\s+)?(?:float|half|int|uint)[24]\s*\*\s*\)\s*\(?\s*(?:X|A|B)\b", line):
            global_vec_load_count += 1
        elif re.search(r"reinterpret_cast\s*<\s*(?:const\s+)?(?:float|half|int|uint)[24]\s*\*\s*>\s*\(\s*(?:X|A|B|aligned_ptr)\b", line):
            global_vec_load_count += 1

    mismatches: list[str] = []
    if claimed_mechanism == "vectorized_load_aligned" and global_vec_load_count == 0:
        mismatches.append(
            "no_global_vector_load: compiled HIP has 0 global float2/float4 loads (local make_float2 clears do not count)"
        )
    if allreduce_count > 1 and (claimed_mechanism or "").startswith(("vectorized", "register", "multi_block", "hybrid")):
        mismatches.append(
            f"multiple_allreduce: compiled HIP invokes tl::AllReduce {allreduce_count} times; merge accumulators in-register first so only 1 reduce_sum runs"
        )
    if (claimed_mechanism or "").startswith("mmac_") and mmac_call_count == 0:
        mismatches.append(
            "missing_mmac_instruction: compiled HIP contains 0 MMAC calls (possible silent scalar fallback)"
        )

    return {
        "allreduce_count": allreduce_count,
        "syncthreads_count": syncthreads_count,
        "wave_shfl_count": wave_shfl_count,
        "global_vec_load_count": global_vec_load_count,
        "mmac_call_count": mmac_call_count,
        "claim_mismatches": mismatches,
    }
