"""Public repair diagnostics derived from a campaign's own compiler and evaluation records."""
import ast
import math
import re
from collections import Counter


KNOWN_REASONS = frozenset({
    "output_type", "shape", "dtype", "device", "device_or_type", "noncontiguous_output",
    "output_aliases_input", "alias_or_layout", "input_modified", "old_output_overwritten",
    "nonfinite_output", "reference_nonfinite", "residual_intermediate_rounding",
})
KNOWN_FAILURES = frozenset({"numeric_fail", "interface_fail", "reference_error", "runtime_fail"})


def failure_counts(report, shapes):
    groups = {}
    for case in report.get("correctness", {}).get("cases", []):
        shape, status = case.get("shape_id"), case.get("status")
        if shape not in shapes or status in ("passed", "provisional_pass"):
            continue
        reason = case.get("reason")
        if reason not in KNOWN_REASONS:
            if status == "numeric_fail" and case.get("bad_element_count", 0) > 0:
                reason = "tolerance_exceeded"
            else:
                reason = status if status in KNOWN_FAILURES else "check_failed"
        groups.setdefault(shape, Counter())[reason] += 1
    return {shape: dict(counts) for shape, counts in groups.items()}


def softmax_failure_examples(report, shapes):
    """Bounded observations from public v2 cases, without tensors or input seeds."""
    if report.get("task_key") != "softmax_v1" or not report.get("shape_spec"):
        return []
    cases = report.get("correctness", {}).get("cases", [])
    examples = []
    for shape in dict.fromkeys(["L04", "M04", "S02", "S01", *shapes]):
        failed = [c for c in cases if c.get("shape_id") == shape and shape in shapes
                  and c.get("pattern") in ("uniform", "zeros", "tail_probe", "alternating_peak")
                  and c.get("status") == "numeric_fail"]
        if not failed:
            continue
        priority = {"alternating_peak":0, "tail_probe":1, "zeros":2, "uniform":3}
        case = min(failed, key=lambda c: priority[c["pattern"]])
        example = {k:case[k] for k in ("shape_id", "pattern", "status") }
        for key in ("bad_element_count", "max_abs_error", "reference_at_worst", "candidate_at_worst"):
            value = case.get(key)
            if type(value) in (int, float) and math.isfinite(value):
                example[key] = value
        rows = case.get("softmax_rows", {})
        example["row_probability"] = {
            k: rows[k] for k in ("passed", "max_row_error", "limit", "negative")
            if k in rows and (rows[k] is None or type(rows[k]) is bool
                             or (type(rows[k]) in (int, float) and math.isfinite(rows[k])))
        }
        examples.append(example)
        if len(examples) == 4:
            break
    return examples


def citation_binding(parent, citations, owners):
    """Record each model-chosen ID against its frozen owners, preserving order."""
    groups = {"parent": [], "comparison": [], "procedural": []}
    for evidence_id in dict.fromkeys(citations):
        candidates = owners[evidence_id]
        if parent in candidates:
            group = "parent"
        elif candidates:
            group = "comparison"
        else:
            group = "procedural"
        groups[group].append({"id": evidence_id, "owners": candidates})
    return {"parent_id": parent, **groups}


def grid_binding_hints(files):
    """Report obvious grid-arity discrepancies in explicit TileLang device functions."""
    hints = []
    for filename, source in files.items():
        if not filename.endswith(".py"):
            continue
        tree = ast.parse(source, filename=filename)
        languages = {alias.asname for node in tree.body if isinstance(node, ast.Import)
                     for alias in node.names if alias.name == "tilelang.language" and alias.asname}
        for func in ast.walk(tree):
            if not isinstance(func, ast.FunctionDef):
                continue
            dialects = {d.value.id for d in func.decorator_list if isinstance(d, ast.Attribute)
                        and d.attr == "prim_func" and isinstance(d.value, ast.Name)} & languages
            if not dialects:
                continue
            for node in ast.walk(func):
                if not isinstance(node, ast.With):
                    continue
                for item in node.items:
                    expr, target = item.context_expr, item.optional_vars
                    if (not isinstance(expr, ast.Call) or not isinstance(expr.func, ast.Attribute)
                            or expr.func.attr != "Kernel" or not isinstance(expr.func.value, ast.Name)
                            or expr.func.value.id not in dialects or len(expr.args) != 1
                            or isinstance(expr.args[0], ast.Starred)
                            or any(kw.arg != "threads" for kw in expr.keywords)
                            or not isinstance(target, (ast.List, ast.Tuple)) or len(target.elts) < 2
                            or any(isinstance(element, ast.Starred) for element in target.elts)):
                        continue
                    hints.append({"category": "grid_binding_arity", "file": filename, "line": node.lineno,
                                  "hint": "One grid axis supplies one block index. Obtain the thread index separately."})
                    if len(hints) >= 8:
                        return hints
    return hints


COMPILER_SIGNATURES = (
    ("warp_reduce_max() takes 1 positional argument", "wave_reduce_arity",
     "Pinned TileLang uses T.warp_reduce_max(value). Pass one scalar value. Wave width comes from the device target."),
    ("warp_reduce_sum() takes 1 positional argument", "wave_reduce_arity",
     "Pinned TileLang uses T.warp_reduce_sum(value). Pass one scalar value. Wave width comes from the device target."),
    ("[Tilelang Semantic Check] Nested parallel loops are not allowed", "nested_parallel_loops",
     "Flatten the nested parallel indices into one T.Parallel iteration space. Recover row and column "
     "from that index. For row sums, give each element its own squared slot and reduce the column axis "
     "after the parallel fill; concurrent lanes need a reduction before writing a shared row total."),
    ("Invalid for loop, got [", "unsupported_loop_iterable",
     "Use a loop form supported by the pinned TileLang frontend inside the device function."),
    ("Infinite while loop detected in TileLang", "loop_progress_unproven",
     "Check that the loop induction state is updated in the compiled device scope."),
    ("'BufferRegion' object has no attribute 'shape'", "buffer_region_shape",
     "Check the reduction operand signature against the pinned frontend before passing a slice."),
    ("Layout infer conflict", "incompatible_tile_layout",
     "Check fragment layout compatibility at the indicated parallel operation."),
    ("no available layout found", "incompatible_tile_layout",
     "Check fragment shapes and the ownership of lanes at the parallel operation."),
    ("t.get_lanes_or_vscale_factor() == value.dtype().get_lanes_or_vscale_factor()", "lane_count_mismatch",
     "Check scalar and vector lanes of the value and its destination."),
    ("not enough values to unpack", "unpack_arity",
     "Match the number of bindings to the values returned at the failing source location."),
    ("is used outside its defining region", "value_outside_region",
     "Inspect the defining region and scope of the value used after it."),
    ("NameError: name ", "undefined_name", "Check the candidate variable's definition and scope."),
)


def compiler_failure(log, files, *, version="v1"):
    """Return typed causes and the candidate's own source location, never arbitrary log text."""
    diagnostic = {"stage": "compile", "category": "compiler_failed"}
    with log.open("rb") as stream:
        trace = stream.read(128 * 1024).decode(errors="replace")
    source = None
    for line in trace.splitlines():
        frame = re.search(r'File "/candidate/([^"]+)", line (\d{1,8})', line)
        if frame and frame[1] in files:
            source = {"file": frame[1], "line": int(frame[2])}
        if version == "v2":
            matched = next(((key, hint) for signature, key, hint in COMPILER_SIGNATURES if signature in line), None)
            if matched:
                diagnostic.update(category=matched[0], cause=matched[1])
                if matched[0] == "value_outside_region":
                    variable = re.search(r"Immutable variable `([A-Za-z_][A-Za-z0-9_]{0,79})` is used outside its defining region", line)
                    if variable:
                        diagnostic["variable"] = variable[1]
                break
        if "AttributeError: 'BufferLoad' object has no attribute 'shape'" in line:
            if "reduce_op.py" in trace or "T.reduce_" in trace:
                diagnostic["category"] = "reduction_buffer_required"
                diagnostic["cause"] = "The reduction received an indexed scalar BufferLoad where its buffer shape was required."
            else:
                diagnostic["category"] = "buffer_shape_required"
            break
        if "no available layout found" in line or "Inconsistent layouts" in line:
            diagnostic["category"] = "incompatible_tile_layout"
            break
        kind = re.match(r"^(SyntaxError|IndentationError|TypeError|ValueError|AttributeError|AssertionError|NameError):", line)
        if kind:
            diagnostic["category"] = kind[1]
            break
    if source is not None:
        diagnostic["source"] = source
    return diagnostic
