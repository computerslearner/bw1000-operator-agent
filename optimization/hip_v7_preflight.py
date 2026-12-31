"""HIP-Forge v7 Gate 0 preflight wrapper fixing launch-bounds/block-thread false positives.

Delegates all checks to `optimization.hip_verifier.preflight_hip_variant` without modifying
that shared file, and surgically filters `SINGLE_SHAPE_HARDCODED_DIMENSION` false positives
when the offending literal ONLY appears inside comments, `__launch_bounds__(...)`, or
explicit block/wavefront thread-count `constexpr` declarations.
"""
from __future__ import annotations

from math import prod
import re
from typing import Any, Mapping, Sequence

from optimization.hip_gfx936_library import _strip_cpp_comments_and_strings
from optimization.hip_multishape import ABIContract, HIPRegimeVariant, eval_nonneg_int, shape_symbol_map
from optimization.hip_verifier import HIPPreflightReport, preflight_hip_variant

_HARDCODE_MSG_RE = re.compile(r"hardcodes dimension literal\s+(\d+)\b")
_LAUNCH_BOUNDS_RE = re.compile(r"__launch_bounds__\s*\([^)]*\)")
_BLOCK_CONST_RE = re.compile(
    r"\bconstexpr\s+int\s+(?:TPR|BT|BLOCK_THREADS|THREADS|NUM_WAVES)\s*=\s*\d+\s*;"
)


def _strip_launch_and_thread_constants(source: str) -> str:
    """Mask comments/strings via shared C++ lexer, `__launch_bounds__(...)`, and block-thread `constexpr int`."""
    stripped = _strip_cpp_comments_and_strings(source)
    no_lb = _LAUNCH_BOUNDS_RE.sub(" ", stripped)
    return _BLOCK_CONST_RE.sub(" ", no_lb)


def _direct_shared_overrun(code: str, axes: Sequence[str], rows: Sequence[Mapping[str, Any]]):
    """Reject a direct full-axis subscript into a smaller static LDS array.

    Intentionally narrow. This catches unguarded strip-mined loops, including
    aliases of HIP_DIM_* and simple named capacities. It is not a bounds proof.
    """
    arrays = re.findall(r"\b__shared__\s+\w+\s+(\w+)\s*\[\s*(\w+)\s*\]\s*;", code)
    if not arrays:
        return
    defs = re.findall(
        r"(?m)(?:^\s*#\s*define\s+|\b(?:constexpr|const)\s+(?:unsigned\s+)?(?:int|size_t)\s+)"
        r"(\w+)(?:\s*=\s*|[ \t]+)\(?(\w+)\)?[ \t]*(?=;|$)", code,
    )
    loops = list(re.finditer(
        r"\bfor\s*\(\s*(?:[\w:]+\s+)*(\w+)\s*=\s*[^;]+;\s*\1\s*<\s*(\w+)\s*;"
        r"\s*(?:\1\s*(?:\+=\s*[^)]+|\+\+)|\+\+\1)\s*\)\s*(?:\{([^{}]*)\}|([^{};]*;))", code,
    ))
    for row in rows:
        dims = shape_symbol_map(axes, list(row["values"]))
        # Axis names alone are allowed in launch expressions, not C++ code.
        values = {k: v for k, v in dims.items() if k.startswith("HIP_")}

        def number(token):
            return int(token) if token.isdecimal() and len(token) < 15 else values.get(token)

        for name, token in defs:
            if not name.startswith("HIP_") and number(token) is not None:
                values[name] = number(token)
        for loop in loops:
            idx, bound = loop.group(1, 2)
            body = loop.group(3) or loop.group(4) or ""
            if re.search(r"\b(?:if|break|continue|return)\b|\?", body):
                continue
            for buf, capacity in arrays:
                n, cap = number(bound), number(capacity)
                if n is not None and cap is not None and n > cap and re.search(
                    rf"\b{buf}\s*\[\s*{idx}\s*\]", body
                ):
                    return {
                        "code": "SHARED_AXIS_OVERFLOW",
                        "message": f"{row.get('shape_id')}: {buf}[{idx}] has capacity {cap}, "
                                   f"but the unguarded loop goes to {bound}={n}. "
                                   "Keep all reads and writes within the declared extent.",
                    }


def _check_shared_capacity(code, abi, rows, resolved):
    """Lower bound for simple static declarations in one kernel plus dynamic LDS."""
    if code.count("__global__") != 1:
        return
    code = code.split("__global__", 1)[1]
    static = re.findall(r"\b__shared__\s+(\w+)\s+\w+\s*((?:\[\s*[\w+*() -]+\s*\]\s*)+);", code)
    dynamic = re.search(r"\bextern\s+__shared__\s+(\w+)\s+\w+\s*\[\s*\]", code)
    widths = {"float": 4, "int": 4, "unsigned": 4, "__half": 2, "half": 2, "double": 8}
    for row in rows:
        sid = str(row.get("shape_id", "x".join(map(str, row["values"]))))
        if sid not in resolved:
            continue
        symbols = shape_symbol_map(abi.axes, list(row["values"]))
        total = 0
        for kind, declaration in static:
            size = widths.get(kind, 0)
            try:
                for axis in re.findall(r"\[([^\]]+)\]", declaration):
                    size *= eval_nonneg_int(axis.strip(), symbols)
            except ValueError:
                continue
            total += size
        extra = resolved[sid]["shared"]
        if dynamic and not extra:
            return {"code": "EMPTY_DYNAMIC_SHARED", "message": f"{sid}: extern shared has zero launch bytes"}
        if total + extra > 65536:
            return {"code": "SHARED_CAPACITY", "message":
                    f"{sid}: static {total} + dynamic {extra} exceeds 65536 bytes. "
                    "Do not charge static arrays again in shared_bytes_expr."}


def row_alignment_hazards(abi, source, rows):
    """Find unsafe row strides and direct FP16 vector loads with too few guarded elements.

    This is a narrow lint for a common generated pattern. A recognized predicate
    does not establish control-flow dominance or prove the fallback is correct.
    """
    if tuple(abi.axes) != ("M", "N"):
        return []
    code = _strip_cpp_comments_and_strings(source)
    half = {a.name for a in abi.args if a.dtype == "float16" and a.ndim == 2}
    widths = {"uint4": 8, "int4": 8, "float4": 8, "uint2": 4, "float2": 4, "__half2": 2, "half2": 2}
    cast = re.compile(r"reinterpret_cast\s*<\s*(?:const\s+)?(\w+)\s*(?:const\s*)?\*\s*>"
                      r"\s*\(\s*(\w+)(?:\s*\+\s*([^;()]+))?\s*\)")
    # Normalize scalar address arithmetic only. Ignore casts of local packets.
    addresses = re.sub(r"static_cast\s*<\s*(?:size_t|int|long|uint64_t)\s*>\s*\((\w+)\)", r"\1", code)
    strides = {"HIP_DIM_N", "HIP_DIM_1", *re.findall(r"\b(\w+)\s*=\s*HIP_DIM_(?:N|1)\s*;", addresses)}
    def row_stride(base, index):
        terms = re.sub(r"[()\s]", "", index).split("*")
        return base in half and len(terms) == 2 and any(t in strides for t in terms)

    pointers = set()
    for name, base, index in re.findall(r"\b(\w+)\s*=\s*(\w+)\s*\+\s*([^;{}]+);", addresses):
        if row_stride(base, index):
            pointers.add(name)
    hazards = []
    # An indexed packet pointer advances by sizeof(packet), not by the divisor
    # used for the row count. A uint4* with N/4 packets read a second row.
    packets = {}
    for match in cast.finditer(addresses):
        kind, base, offset = match.groups()
        alias = re.search(r"\b(\w+)\s*=\s*$", addresses[:match.start()])
        if alias and base in pointers and not offset and kind in widths:
            packets[alias[1]] = kind
    counts = {name: int(divisor) for name, length, divisor in
              re.findall(r"\b(\w+)\s*=\s*(\w+)\s*/\s*(\d{1,5})\s*;", addresses) if length in strides}
    # Row-base alignment does not protect a lane loading a wider packet than
    # its scalar starting distance and loop bound. Match direct loads only.
    lane = {"threadIdx.x", *re.findall(r"\b(\w+)\s*=\s*threadIdx\.x\s*;", addresses)}
    for loop in re.finditer(r"\bfor\s*\([^;{}]*;\s*(\w+)\s*(?:\+\s*(\d{1,5}))?\s*<\s*(\w+)\s*;"
                            r"[^){}]*\)\s*\{([^{}]*)\}", addresses):
        index, extra, bound, body = loop.groups()
        if re.search(r"\b(?:if|break|continue|return)\b|\?", body):
            continue
        if bound in counts and not extra:
            for ptr, kind in packets.items():
                if (0 < counts[bound] < widths[kind] and
                        re.search(rf"\b{re.escape(ptr)}\s*\[\s*{re.escape(index)}\s*\]", body)):
                    hazards.append({"code": "ROW_VECTOR_SPAN", "message":
                        f"{kind} loads {widths[kind]} FP16 at a time, but {bound} counts packets of "
                        f"{counts[bound]} FP16. Match count and tail to packet width."})
        if bound not in strides:
            continue
        starts = re.findall(rf"\b{re.escape(index)}\s*=\s*([\w.]+)\s*\*\s*(\d{{1,5}})\s*;",
                            addresses[:loop.start()] + loop.group().split(";", 1)[0] + ";")
        if not starts or starts[-1][0] not in lane:
            continue
        step, guarded = int(starts[-1][1]), int(extra or 0) + 1
        for load in cast.finditer(body):
            kind, base, offset = load.groups()
            width = widths.get(kind, 0)
            if (base in pointers and (offset or "").strip() == index and body[:load.start()].rstrip().endswith("*")
                    and 0 < step < width and guarded < width):
                hazards.append({"code": "ROW_VECTOR_SPAN", "message":
                    f"{kind} loads {width} FP16 elements at {base} + {index}, but the guard covers "
                    f"{guarded} FP16 and adjacent lanes start {step} apart. Match lane spacing and "
                    "loop bounds to the actual packet width and handle the scalar tail separately."})
    for kind, ptr, offset in sorted(set(cast.findall(addresses))):
        if kind not in widths or not (row_stride(ptr, offset) if offset else ptr in pointers):
            continue
        width = widths[kind]
        term = re.escape(ptr) + (r"\s*\+\s*" + re.escape(offset.strip()) if offset else "")
        if re.search(rf"\b(?:hlk_is_aligned16|reinterpret_cast\s*<\s*uintptr_t\s*>)\s*\(\s*{term}\s*\)", addresses):
            continue
        if any(re.search(rf"\b{s}\s*(?:%\s*{width}|&\s*{width-1})\s*\)?\s*[!=]=\s*0\b", code)
               for s in strides):
            continue
        for row in rows:
            if len(row["values"]) != 2:
                continue
            m, n = row["values"]
            if m > 1 and n >= width and n % width:
                hazards.append({"code": "ROW_VECTOR_ALIGNMENT", "message":
                    f"{row.get('shape_id')}: FP16 row stride {2*n} bytes cannot ensure {2*width}-byte "
                    f"alignment of {ptr} for {kind}. Guard each row base and use a scalar fallback "
                    "for unaligned rows. A tail loop alone does not align the start."})
                break
    return hazards


def _matrix_store_bound(code, abi, rows, resolved):
    """Prove undercoverage only for a single non-looping scalar output store."""
    if (abi.task_key not in ("matmul_v1", "matmul_bias_silu_v1") or code.count("__global__") != 1
            or abi.args[-1].name != "output" or re.search(r"#\s*(?!pragma\b)\w", code)):
        return
    kernel = code.split("__global__", 1)[1].partition("{")[2]
    # Any alias, vector access, lambda, alternate write or unrecognized loop leaves
    # coverage to the device checks. The bound need not prove the indices are unique.
    if (len(re.findall(r"\boutput\b", kernel)) != 1 or
            re.search(r"\b(?:do|while|goto|asm|__asm__)\b|\[\s*[&=]", kernel)):
        return
    store = re.search(r"\boutput\s*\[[^;\[\]]+\]\s*=(?!=)", kernel)
    if store is None:
        return
    before = kernel[:store.start()]
    for loop in re.finditer(r"\bfor\b", before):
        body = re.match(r"for\s*\([^()]*\)\s*\{", before[loop.start():])
        if body is None:
            return
        level = 1
        for char in before[loop.start() + body.end():]:
            level += int(char == "{") - int(char == "}")
            if not level:
                break
        if level:
            return
    for row in rows:
        sid = str(row.get("shape_id", "x".join(map(str, row["values"]))))
        launch = resolved.get(sid)
        if not launch or launch.get("extra_calls"):
            continue
        dims = dict(zip(abi.axes, row["values"]))
        slots = prod(launch["block"]) * prod(launch["grid"])
        required = dims["M"] * dims["N"]
        if slots < required:
            return {"code": "INSUFFICIENT_OUTPUT_STORES", "message":
                    f"{sid}: one scalar store per thread can write at most {slots} of {required} outputs. "
                    "Check block and grid coverage, per-thread stores and edge guards."}


def preflight_hip_variant_v7(
    abi: ABIContract,
    variant: HIPRegimeVariant,
    regime_shapes: Sequence[Mapping[str, Any]],
    *,
    extra_probe_dims: Sequence[Sequence[int]] = (),
    custom_splits: Sequence[Mapping[str, Any]] = (),
) -> HIPPreflightReport:
    """Run Gate 0 preflight with surgical exemption for launch/block-thread constants."""
    rep = preflight_hip_variant(
        abi,
        variant,
        regime_shapes,
        extra_probe_dims=extra_probe_dims,
        custom_splits=custom_splits,
    )
    code = _strip_cpp_comments_and_strings(variant.hip_source)
    hazard = (_direct_shared_overrun(code, abi.axes, regime_shapes)
              or _check_shared_capacity(code, abi, regime_shapes, rep.resolved_launches)
              or _matrix_store_bound(code, abi, regime_shapes, rep.resolved_launches))
    if hazard:
        rep.errors.insert(0, hazard)
        rep.passed = False
    alignment = row_alignment_hazards(abi, variant.hip_source, regime_shapes)
    if alignment:
        rep.errors[:0] = alignment
        rep.passed = False
    if rep.passed or not rep.errors:
        return rep

    masked_code = _strip_launch_and_thread_constants(variant.hip_source)
    kept_errors: list[dict[str, str]] = []
    for err in rep.errors:
        if err.get("code") == "SINGLE_SHAPE_HARDCODED_DIMENSION":
            m = _HARDCODE_MSG_RE.search(str(err.get("message") or ""))
            if m:
                lit = m.group(1)
                if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(lit)}(?![A-Za-z0-9_])", masked_code):
                    continue
        kept_errors.append(err)

    return HIPPreflightReport(
        passed=not kept_errors,
        errors=kept_errors,
        warnings=list(rep.warnings),
        resolved_launches=dict(rep.resolved_launches),
    )
