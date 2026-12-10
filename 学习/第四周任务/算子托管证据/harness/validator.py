"""Pre-flight proposal schema, patch applicability, and AST scope validator."""
import ast
import difflib
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.source_preflight import validate_sources
from optimization.candidates import apply_diff, encode_unified_diff, read_tree, write_sources

TEST_SHAPE_CONSTANTS = {33, 64, 128, 256, 1003, 1024, 4097, 16384}
DISALLOWED_TORCH_ATTRS = {
    "sum", "nansum", "mean", "std", "var", "amax", "amin", "max", "min",
    "matmul", "mm", "bmm", "addmm", "einsum", "linalg", "ops",
}


def _check_ast_scope(source_text: str, filename: str) -> list[str]:
    errors: list[str] = []
    tree = ast.parse(source_text, filename=filename)
    shape_params = {"m", "n", "M", "N"}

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
                            f"Shape hardcoding forbidden at line {sub.lineno}: branching on {sorted(hit_names)} against test dimension {sorted(hit_consts)}"
                        )
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "torch":
            if node.attr in DISALLOWED_TORCH_ATTRS:
                errors.append(f"Library fallback forbidden at line {node.lineno}: torch.{node.attr} is not allowed in kernel candidates")
        if isinstance(node, ast.ImportFrom) and node.module and (
            node.module.startswith("torch.nn") or node.module.startswith("torch._VF")
        ):
            errors.append(f"Disallowed import at line {node.lineno}: {node.module}")
    return errors


def _build_diff_from_edits(parent_text: str, entry: str, edits: list) -> tuple[str | None, list[str]]:
    if not isinstance(edits, list) or not edits:
        return None, ["'edits' must be a non-empty list of {'target': str, 'replacement': str} objects"]
    updated = parent_text
    errors: list[str] = []
    for idx, item in enumerate(edits):
        if not isinstance(item, dict) or not isinstance(item.get("target"), str) or not isinstance(item.get("replacement"), str):
            errors.append(f"edits[{idx}] must contain string fields 'target' and 'replacement'")
            continue
        target = item["target"]
        if not target:
            errors.append(f"edits[{idx}].target must be non-empty")
            continue
        count = updated.count(target)
        if count == 0:
            errors.append(f"edits[{idx}].target not found in {entry} (check exact whitespace/lines)")
        elif count > 1:
            errors.append(f"edits[{idx}].target matched {count} times in {entry}; include more context lines to make it unique")
        else:
            updated = updated.replace(target, item["replacement"], 1)
    if errors:
        return None, errors
    diff_lines = list(difflib.unified_diff(
        parent_text.splitlines(True),
        updated.splitlines(True),
        fromfile=f"a/{entry}",
        tofile=f"b/{entry}",
    ))
    if not diff_lines:
        return None, ["edits produced no change relative to parent source"]
    return "".join(diff_lines), []


def validate_proposal_and_patch(
    parent_files: dict[str, bytes],
    entry: str,
    proposal: dict,
) -> tuple[bool, list[str], dict[str, bytes] | None]:
    errors: list[str] = []
    if not isinstance(proposal, dict):
        return False, ["proposal must be a JSON object"], None

    for field in ("hypothesis", "expected_observation", "falsification"):
        val = proposal.get(field)
        if not isinstance(val, str) or len(val.strip()) < 5:
            errors.append(f"Field '{field}' is required and must be a descriptive non-empty string (>= 5 chars)")

    plan = proposal.get("plan") or {"block": 256, "threads": 128}
    if not isinstance(plan, dict):
        errors.append("Field 'plan' must be an object with integer 'block' and 'threads'")
    else:
        for k, hi in (("block", 65536), ("threads", 1024)):
            v = plan.get(k)
            if type(v) is not int or not (1 <= v <= hi):
                errors.append(f"plan.{k} must be an integer in [1, {hi}], got {v!r}")

    has_diff = isinstance(proposal.get("unified_diff"), str) and bool(proposal.get("unified_diff").strip())
    has_edits = proposal.get("edits") is not None
    diff_text: str | None = None
    if has_edits and not has_diff:
        diff_text, edit_errs = _build_diff_from_edits(parent_files[entry].decode("utf-8"), entry, proposal["edits"])
        errors.extend(edit_errs)
    elif has_diff:
        diff_text = proposal["unified_diff"]
    else:
        errors.append("Provide either 'unified_diff' (standard git unified diff) or 'edits' ([{'target': ..., 'replacement': ...}])")

    patched_files: dict[str, bytes] | None = None
    canonical_diff_bytes: bytes | None = None
    if diff_text is not None:
        raw_lines = [ln if ln.endswith("\n") else ln + "\n" for ln in diff_text.splitlines()]
        canonical_diff_bytes = encode_unified_diff(raw_lines)
        try:
            with TemporaryDirectory(prefix="w4-validate-") as td:
                root = Path(td) / "source"
                write_sources(root, parent_files)
                apply_diff(root, canonical_diff_bytes)
                patched_files = read_tree(root)
        except Exception as exc:
            errors.append(f"Patch validation failed: {exc}")
            patched_files = None

    if patched_files is not None:
        if patched_files == parent_files:
            errors.append("Patch leaves source files unchanged")
        elif set(patched_files.keys()) != {entry}:
            errors.append(f"Only '{entry}' may be modified; got files {sorted(patched_files.keys())}")
        else:
            try:
                validate_sources(patched_files, entry, shape_arity=2)
            except Exception as exc:
                errors.append(f"Source structure preflight failed: {exc}")
            try:
                scope_errs = _check_ast_scope(patched_files[entry].decode("utf-8"), entry)
                errors.extend(scope_errs)
            except SyntaxError as exc:
                errors.append(f"Python syntax error in patched {entry}: {exc}")

    if errors:
        return False, errors, None
    assert patched_files is not None and canonical_diff_bytes is not None
    result = dict(patched_files)
    result["__canonical_diff__"] = canonical_diff_bytes
    return True, [], result
