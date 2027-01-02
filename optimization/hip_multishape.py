"""Multi-shape geometric regime routing, symbolic launch specs, and HIP portfolio synthesis.

This module keeps multi-shape operator optimization as a first-class abstraction
for BW1000 (gfx936) without touching frozen v2 runner/candidate contracts.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import pprint
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from runner.contract import ROOT

DEFAULT_REGIME_CONFIG = ROOT / "configs/hip_multishape_regimes_v1.json"
REGIME_SPEC_VERSION = "hip-multishape-regimes-v1"

_SAFE_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_ALLOWED_SPLIT_OPS = {">", ">=", "<", "<="}
_ALLOWED_EXPR_FUNCS = {"ceildiv", "min", "max"}


def _ceildiv(a: int, b: int) -> int:
    if type(a) is not int or type(b) is not int or b <= 0:
        raise ValueError("ceildiv requires integer dividend and positive integer divisor")
    return (a + b - 1) // b


def _eval_ast_int(node: ast.AST, symbols: Mapping[str, int]) -> int:
    if isinstance(node, ast.Expression):
        return _eval_ast_int(node.body, symbols)
    if isinstance(node, ast.Constant):
        if type(node.value) is not int:
            raise ValueError(f"only integer literals are allowed in launch expressions, got {node.value!r}")
        return int(node.value)
    if isinstance(node, ast.Name):
        if node.id not in symbols:
            raise ValueError(f"unknown symbol in launch expression: {node.id!r}")
        return int(symbols[node.id])
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _eval_ast_int(node.operand, symbols)
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp):
        left = _eval_ast_int(node.left, symbols)
        right = _eval_ast_int(node.right, symbols)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv):
            if right <= 0:
                raise ValueError("floor division requires positive integer divisor")
            return left // right
        if isinstance(node.op, ast.Mod):
            if right <= 0:
                raise ValueError("modulo requires positive integer divisor")
            return left % right
        raise ValueError(f"disallowed operator in launch expression: {type(node.op).__name__}")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fname = node.func.id
        if fname not in _ALLOWED_EXPR_FUNCS or node.keywords:
            raise ValueError(f"disallowed function call in launch expression: {fname!r}")
        args = [_eval_ast_int(arg, symbols) for arg in node.args]
        if fname == "ceildiv":
            if len(args) != 2:
                raise ValueError("ceildiv expects exactly 2 arguments")
            return _ceildiv(args[0], args[1])
        if not args:
            raise ValueError(f"{fname} expects at least 1 argument")
        return min(args) if fname == "min" else max(args)
    raise ValueError(f"unsupported AST node in launch expression: {type(node).__name__}")


def eval_nonneg_int(expr: int | str, symbols: Mapping[str, int]) -> int:
    """Safely evaluate a non-negative integer launch/shared-memory expression."""
    if type(expr) is int:
        val = expr
    elif isinstance(expr, str) and expr.strip():
        try:
            tree = ast.parse(expr.strip(), mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"invalid launch expression syntax: {expr!r}") from exc
        val = _eval_ast_int(tree, symbols)
    else:
        raise ValueError(f"launch expression must be int or non-empty str, got {expr!r}")
    if val < 0:
        raise ValueError(f"launch expression evaluated to negative value {val}: {expr!r}")
    return val


def eval_launch_dim(expr: int | str, symbols: Mapping[str, int]) -> int:
    """Safely evaluate a strictly positive grid/block dimension expression."""
    val = eval_nonneg_int(expr, symbols)
    if val <= 0:
        raise ValueError(f"grid/block dimension must be positive, got {val} from {expr!r}")
    return val


def load_hip_regime_config(path: Path | str | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else DEFAULT_REGIME_CONFIG
    data = json.loads(target.read_text(encoding="utf-8"))
    if data.get("spec_version") != REGIME_SPEC_VERSION:
        raise ValueError(f"unsupported regime config version: {data.get('spec_version')!r}")
    if not isinstance(data.get("task_family_map"), Mapping) or not isinstance(data.get("operator_families"), Mapping):
        raise ValueError("invalid hip_multishape_regimes config structure")
    return data


def shape_symbol_map(axes: Sequence[str], values: Sequence[int]) -> dict[str, int]:
    if len(axes) != len(values) or not axes:
        raise ValueError(f"axes/values length mismatch: {axes!r} vs {values!r}")
    syms: dict[str, int] = {}
    prod = 1
    for idx, (axis, val) in enumerate(zip(axes, values)):
        if type(val) is not int or val <= 0:
            raise ValueError(f"shape dimension {axis} must be a positive int, got {val!r}")
        ax = str(axis)
        syms[ax] = val
        syms[f"HIP_DIM_{ax}"] = val
        syms[f"HIP_DIM_{idx}"] = val
        prod *= val
    syms["NUMEL"] = prod
    syms["HIP_NUMEL"] = prod
    return syms


def validate_custom_split(split: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a monotonic geometric split rule and forbid exact-point equality cheating."""
    required = {"parent_regime", "child_regime", "expr", "op", "threshold"}
    if not isinstance(split, Mapping) or not required.issubset(split):
        raise ValueError(f"custom split must define {sorted(required)}")
    parent_regime = str(split["parent_regime"])
    child_regime = str(split["child_regime"])
    if not _SAFE_IDENT.fullmatch(parent_regime) or not _SAFE_IDENT.fullmatch(child_regime):
        raise ValueError("split regime identifiers must be safe ASCII identifiers")
    if parent_regime == child_regime:
        raise ValueError("split child_regime must differ from parent_regime")
    op = str(split["op"])
    if op not in _ALLOWED_SPLIT_OPS:
        raise ValueError(
            f"custom split op {op!r} is forbidden; only monotonic inequalities "
            f"{sorted(_ALLOWED_SPLIT_OPS)} are allowed (exact-point equality lookup is forbidden)"
        )
    expr = str(split["expr"]).strip()
    if "==" in expr or "!=" in expr:
        raise ValueError("exact-point equality predicates are forbidden in custom splits")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid custom split expr {expr!r}: {exc}") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mod, ast.FloorDiv)):
            if isinstance(node.right, ast.Constant) and type(node.right.value) is int and node.right.value <= 0:
                raise ValueError(f"custom split expr {expr!r} requires positive divisor")
            if (
                isinstance(node.right, ast.UnaryOp)
                and isinstance(node.right.op, ast.USub)
                and isinstance(node.right.operand, ast.Constant)
                and type(node.right.operand.value) is int
                and node.right.operand.value >= 0
            ):
                raise ValueError(f"custom split expr {expr!r} requires positive divisor")
    threshold = split["threshold"]
    if type(threshold) is not int or threshold <= 0:
        raise ValueError("custom split threshold must be a positive integer")
    return {
        "parent_regime": parent_regime,
        "child_regime": child_regime,
        "expr": expr,
        "op": op,
        "threshold": threshold,
    }


def _match_split(split: Mapping[str, Any], symbols: Mapping[str, int]) -> bool:
    val = eval_nonneg_int(split["expr"], symbols)
    thr = int(split["threshold"])
    op = split["op"]
    if op == ">":
        return val > thr
    if op == ">=":
        return val >= thr
    if op == "<":
        return val < thr
    if op == "<=":
        return val <= thr
    raise ValueError(f"unsupported split op: {op!r}")


def contract_geometry(task_key, dims, contract):
    """Infer geometry from named tensor axes, without consulting a tuning catalog."""
    if contract is None:
        from runner.task_registry import get_task_adapter
        try:
            task = get_task_adapter(task_key).task
        except ValueError:
            task = None
        contract = dict(axes=task.dimensions, **getattr(task.reference, "tensor_layout", {})) if task else {}
    axes = tuple(contract.get("axes", [f"D{i}" for i in range(len(dims))]))
    symbols = shape_symbol_map(axes, dims)
    inputs = [tuple(t) for t in contract.get("input_axes", ())]
    output = tuple(contract.get("output_axes", ()))
    reduced = tuple(contract.get("reduction_axes", ()))
    family = "generic"
    regime = "whole"
    if inputs and contract.get("contiguous") is True:
        if (len(output)==2 and len(reduced)==1 and len(inputs)>=2
                and inputs[:2]==[(output[0],reduced[0]),(reduced[0],output[1])]):
            family = "gemm_2d"
            regime = "tile_aligned" if all(symbols[k]%16==0 for k in (*output,*reduced)) else "tile_tail"
        elif reduced and reduced==inputs[0][-len(reduced):]:
            family = "row_reduction"
            width = math.prod(symbols[k] for k in reduced)
            regime = "row_tail" if width%8 else "row_wide" if width>=2048 else "row_aligned"
        elif not reduced and output and all(t==output for t in inputs):
            family = "elementwise"
            regime = "linear_aligned" if symbols["NUMEL"]%8==0 else "linear_tail"
    return family, axes, regime


def classify_operator_shape(
    task_key: str,
    dims: Sequence[int],
    *,
    custom_splits: Sequence[Mapping[str, Any]] = (),
    config: Mapping[str, Any] | None = None,
    regime_mode: str = "prior",
    contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify any known or unseen operator shape into a BW1000 geometric regime."""
    if regime_mode not in ("prior", "single"):
        raise ValueError(f"unsupported regime_mode: {regime_mode!r}; expected 'prior' or 'single'")
    cfg = config if config is not None else load_hip_regime_config()
    task_map = cfg["task_family_map"]
    if task_key in task_map:
        family = str(task_map[task_key])
        fam_cfg = cfg["operator_families"][family]
        axes = tuple(fam_cfg["axes"])
    else:
        family, axes, inferred = contract_geometry(task_key, dims, contract)
    values = tuple(int(v) for v in dims)
    symbols = shape_symbol_map(axes, values)

    if regime_mode == "single":
        base_regime = "all_shapes"
        meta = {
            "skip_default_search": False,
            "bottleneck_prior": "auto_discovered_from_single_root",
        }
    elif task_key not in task_map:
        base_regime = inferred
        meta = {"skip_default_search":False, "bottleneck_prior":"unknown"}
    else:
        if family == "elementwise":
            numel = symbols["NUMEL"]
            if numel <= 4096:
                base_regime = "decode_tiny"
            elif numel % 8 == 0:
                base_regime = "medium_aligned" if numel <= 1048576 else "large_streaming"
            else:
                base_regime = "unaligned_tail"
        elif family == "swiglu":
            numel = symbols["NUMEL"]
            inner = symbols["I"]
            if numel <= 4096:
                base_regime = "decode_tiny"
            elif inner % 8 == 0:
                base_regime = "medium_aligned" if numel <= 1048576 else "large_streaming"
            else:
                base_regime = "unaligned_tail"
        elif family == "row_reduction_norm":
            m, n = symbols["M"], symbols["N"]
            if m <= 16 and n <= 256:
                base_regime = "decode_short"
            elif n % 8 != 0:
                base_regime = "irregular_row_tail"
            elif m >= 512 and n <= 1024:
                base_regime = "tall_narrow"
            elif n >= 2048 and n % 8 == 0:
                base_regime = "wide_aligned"
            else:
                base_regime = "balanced_aligned"
        elif family == "matmul_and_fused":
            m, n, k = symbols["M"], symbols["N"], symbols["K"]
            if max(m, n, k) <= 128:
                base_regime = "small_decode"
            elif (m % 16 != 0) or (n % 16 != 0) or (k % 16 != 0):
                base_regime = "irregular_tail"
            elif n >= 2 * m and n >= 1024:
                base_regime = "wide_long_k"
            elif m >= 2 * n and m >= 1024:
                base_regime = "tall_long_k"
            elif m * n <= 262144:
                base_regime = "medium_cu_fill"
            else:
                base_regime = "large_square"
        else:
            raise ValueError(f"unsupported operator family: {family!r}")

        regime_lookup = {r["regime_id"]: r for r in fam_cfg["regimes"]}
        meta = regime_lookup[base_regime]
    regime_id = base_regime
    for raw_split in custom_splits:
        split = validate_custom_split(raw_split)
        if split["parent_regime"] == regime_id and _match_split(split, symbols):
            regime_id = split["child_regime"]

    return {
        "regime_id": regime_id,
        "base_regime_id": base_regime,
        "family": family,
        "axes": list(axes),
        "values": list(values),
        "symbols": symbols,
        "skip_default_search": bool(meta["skip_default_search"]),
        "bottleneck_prior": str(meta["bottleneck_prior"]),
    }


def partition_task_shapes(
    task_key: str,
    shapes: Sequence[Mapping[str, Any]],
    *,
    custom_splits: Sequence[Mapping[str, Any]] = (),
    config: Mapping[str, Any] | None = None,
    regime_mode: str = "prior",
) -> dict[str, list[dict[str, Any]]]:
    """Group all registered or holdout shapes for a task by geometric regime_id."""
    cfg = config if config is not None else load_hip_regime_config()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in shapes:
        dims = row.get("values")
        if not isinstance(dims, Sequence) or isinstance(dims, (str, bytes)):
            raise ValueError(f"shape record missing values: {row!r}")
        info = classify_operator_shape(
            task_key,
            dims,
            custom_splits=custom_splits,
            config=cfg,
            regime_mode=regime_mode,
        )
        grouped.setdefault(info["regime_id"], []).append({
            **dict(row),
            "regime_id": info["regime_id"],
            "base_regime_id": info["base_regime_id"],
            "skip_default_search": info["skip_default_search"],
            "bottleneck_prior": info["bottleneck_prior"],
        })
    return grouped


@dataclass(frozen=True)
class TensorArgSpec:
    name: str
    role: str
    dtype: str
    c_type: str
    is_const: bool
    ndim: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "dtype": self.dtype,
            "c_type": self.c_type,
            "is_const": self.is_const,
            "ndim": self.ndim,
        }


@dataclass(frozen=True)
class ABIContract:
    task_key: str
    task_hash: str
    axes: tuple[str, ...]
    args: tuple[TensorArgSpec, ...]
    numeric_profile: str
    precision_rules: tuple[str, ...]

    def expected_signature(self, symbol: str) -> str:
        params = ", ".join(f"{arg.c_type} {arg.name}" for arg in self.args)
        return f'extern "C" __global__ void {symbol}({params})'

    def render_abi_preamble(self, dims: Sequence[int], entry_symbol: str) -> str:
        symbols = shape_symbol_map(self.axes, dims)
        lines = [
            "// Auto-generated read-only BW1000 (gfx936) shape & ABI preamble.",
            "#include <hip/hip_runtime.h>",
            "#include <hip/hip_fp16.h>",
            "#include <stdint.h>",
            "",
        ]
        for idx, (axis, val) in enumerate(zip(self.axes, dims)):
            lines.append(f"#ifndef HIP_DIM_{idx}")
            lines.append(f"#define HIP_DIM_{idx} {int(val)}")
            lines.append("#endif")
            lines.append(f"#ifndef HIP_DIM_{axis}")
            lines.append(f"#define HIP_DIM_{axis} {int(val)}")
            lines.append("#endif")
        lines.append("#ifndef HIP_NUMEL")
        lines.append(f"#define HIP_NUMEL {symbols['NUMEL']}")
        lines.append("#endif")
        lines.append("")
        lines.append(HIP_SHAPE_ABI_HEADER.rstrip())
        lines.append(f"// Expected kernel entry: {self.expected_signature(entry_symbol)}")
        lines.append("")
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_key": self.task_key,
            "task_hash": self.task_hash,
            "axes": list(self.axes),
            "args": [arg.to_dict() for arg in self.args],
            "numeric_profile": self.numeric_profile,
            "precision_rules": list(self.precision_rules),
        }


@dataclass(frozen=True)
class HIPLaunchSpec:
    symbol: str
    block: tuple[int, int, int]
    grid_expr: tuple[int | str, int | str, int | str]
    shared_bytes_expr: int | str = 0
    arg_indices: tuple[int, ...] | None = None
    workspace: tuple[tuple[tuple[int | str, ...], str], ...] = ()
    extra_calls: tuple["HIPLaunchSpec", ...] = ()

    def _resolve_single(
        self,
        symbols: Mapping[str, int],
        total_slots: int,
    ) -> dict[str, Any]:
        if not _SAFE_IDENT.fullmatch(self.symbol):
            raise ValueError(f"invalid kernel symbol name: {self.symbol!r}")
        if len(self.block) != 3 or len(self.grid_expr) != 3:
            raise ValueError("block and grid_expr must each have 3 elements [x, y, z]")
        block = [eval_launch_dim(b, symbols) for b in self.block]
        grid = [eval_launch_dim(g, symbols) for g in self.grid_expr]
        shared = eval_nonneg_int(self.shared_bytes_expr, symbols)
        if math.prod(block) > 1024:
            raise ValueError(f"block threads exceed BW1000 limit 1024: {block}")
        if math.prod(grid) > 2**28:
            raise ValueError(f"grid blocks exceed limit 2^28: {grid}")
        if shared > 65536:
            raise ValueError(f"dynamic shared memory exceeds 64 KiB limit: {shared}")
        indices = list(range(total_slots)) if self.arg_indices is None else list(self.arg_indices)
        if not indices or any(type(i) is not int or not (0 <= i < total_slots) for i in indices):
            raise ValueError(f"invalid arg_indices {indices!r} for total tensor slots {total_slots}")
        return {
            "symbol": self.symbol,
            "grid": grid,
            "block": block,
            "shared": shared,
            "args": indices,
        }

    def resolve_for_dims(self, axes: Sequence[str], dims: Sequence[int], arity: int) -> dict[str, Any]:
        symbols = shape_symbol_map(axes, dims)
        resolved_ws: list[list[Any]] = []
        for ws_dims_expr, ws_dtype in self.workspace:
            if ws_dtype not in ("float16", "float32"):
                raise ValueError(f"unsupported workspace dtype: {ws_dtype!r}")
            ws_dims = [eval_launch_dim(d, symbols) for d in ws_dims_expr]
            resolved_ws.append([ws_dims, ws_dtype])
        total_slots = arity + len(resolved_ws)
        primary = self._resolve_single(symbols, total_slots)
        resolved_extras = [ec._resolve_single(symbols, total_slots) for ec in self.extra_calls]
        out = {**primary, "workspace": resolved_ws}
        if resolved_extras:
            out["extra_calls"] = resolved_extras
        return out

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "symbol": self.symbol,
            "block": list(self.block),
            "grid_expr": list(self.grid_expr),
            "shared_bytes_expr": self.shared_bytes_expr,
            "arg_indices": list(self.arg_indices) if self.arg_indices is not None else None,
            "workspace": [[list(d), dt] for d, dt in self.workspace],
        }
        if self.extra_calls:
            doc["extra_calls"] = [ec.to_dict() for ec in self.extra_calls]
        return doc

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HIPLaunchSpec":
        ws_raw = data.get("workspace") or []
        workspace = tuple((tuple(item[0]), str(item[1])) for item in ws_raw)
        arg_indices = data.get("arg_indices")
        extras_raw = data.get("extra_calls") or []
        extra_calls = tuple(cls.from_dict(item) for item in extras_raw)
        return cls(
            symbol=str(data["symbol"]),
            block=tuple(int(v) for v in data["block"]),
            grid_expr=tuple(data["grid_expr"]),
            shared_bytes_expr=data.get("shared_bytes_expr", 0),
            arg_indices=tuple(int(i) for i in arg_indices) if arg_indices is not None else None,
            workspace=workspace,
            extra_calls=extra_calls,
        )


def resolve_launch_calls(resolved: Mapping[str, Any], *, binary: int = 0) -> list[dict[str, Any]]:
    """Expand a `resolve_for_dims` dict into `graph['calls']` entries (single or multi-kernel)."""
    calls = [{
        "binary": binary,
        "symbol": resolved["symbol"],
        "args": resolved["args"],
        "grid": resolved["grid"],
        "block": resolved["block"],
        "shared": resolved["shared"],
    }]
    for ec in resolved.get("extra_calls") or ():
        calls.append({
            "binary": binary,
            "symbol": ec["symbol"],
            "args": ec["args"],
            "grid": ec["grid"],
            "block": ec["block"],
            "shared": ec["shared"],
        })
    return calls


@dataclass(frozen=True)
class HIPRegimeVariant:
    regime_id: str
    hip_source: str
    launch_spec: HIPLaunchSpec
    primitive_id: str
    parent_regime_source: str = "G0"
    round_index: int = 0

    @property
    def source_sha256(self) -> str:
        return hashlib.sha256(self.hip_source.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime_id": self.regime_id,
            "hip_source": self.hip_source,
            "source_sha256": self.source_sha256,
            "launch_spec": self.launch_spec.to_dict(),
            "primitive_id": self.primitive_id,
            "parent_regime_source": self.parent_regime_source,
            "round_index": self.round_index,
        }


@dataclass(frozen=True)
class MultiShapePortfolio:
    task_key: str
    task_hash: str
    shape_spec_version: str
    g0_candidate_id: str
    g0_source_py: str
    abi: ABIContract
    variants: dict[str, HIPRegimeVariant] = field(default_factory=dict)
    custom_splits: tuple[dict[str, Any], ...] = ()
    regime_mode: str = "prior"

    def with_variant(
        self,
        variant: HIPRegimeVariant,
        *,
        extra_splits: Sequence[Mapping[str, Any]] = (),
    ) -> "MultiShapePortfolio":
        new_variants = dict(self.variants)
        new_variants[variant.regime_id] = variant
        validated_splits = list(self.custom_splits)
        for sp in extra_splits:
            v = validate_custom_split(sp)
            if v not in validated_splits:
                validated_splits.append(v)
        return MultiShapePortfolio(
            task_key=self.task_key,
            task_hash=self.task_hash,
            shape_spec_version=self.shape_spec_version,
            g0_candidate_id=self.g0_candidate_id,
            g0_source_py=self.g0_source_py,
            abi=self.abi,
            variants=new_variants,
            custom_splits=tuple(validated_splits),
            regime_mode=self.regime_mode,
        )

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "task_key": self.task_key,
            "task_hash": self.task_hash,
            "shape_spec_version": self.shape_spec_version,
            "g0_candidate_id": self.g0_candidate_id,
            "abi": self.abi.to_dict(),
            "regime_mode": self.regime_mode,
            "custom_splits": list(self.custom_splits),
            "variants": {
                rid: {
                    "regime_id": v.regime_id,
                    "source_sha256": v.source_sha256,
                    "primitive_id": v.primitive_id,
                    "launch_spec": v.launch_spec.to_dict(),
                    "round_index": v.round_index,
                }
                for rid, v in sorted(self.variants.items())
            },
        }


HIP_SHAPE_ABI_HEADER = """// Shared read-only BW1000 (gfx936) Wave64, block-reduce, MMAC, and FP16 rounding helpers.
// Silicon-verified on BW1000 gfx936 (DTK 25.04.2). DO NOT REDEFINE any hlk_* symbol in kernel code.
#ifndef HLK_HIP_SHAPE_ABI_H
#define HLK_HIP_SHAPE_ABI_H
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

typedef _Float16 hlk_f16x4 __attribute__((ext_vector_type(4)));
typedef float hlk_f32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ __half hlk_f32_to_f16_rn(float x) {
    return __float2half_rn(x);
}

__device__ __forceinline__ float hlk_f16_to_f32(__half x) {
    return __half2float(x);
}

__device__ __forceinline__ float hlk_wave64_sum_f32(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

__device__ __forceinline__ float hlk_wave64_max_f32(float v) {
    v = fmaxf(v, __shfl_xor(v, 32, 64));
    v = fmaxf(v, __shfl_xor(v, 16, 64));
    v = fmaxf(v, __shfl_xor(v, 8, 64));
    v = fmaxf(v, __shfl_xor(v, 4, 64));
    v = fmaxf(v, __shfl_xor(v, 2, 64));
    v = fmaxf(v, __shfl_xor(v, 1, 64));
    return v;
}

// Multi-wave Wave64 block sum reduction (supports blockDim.x up to 1024; smem_waves needs >= 16 floats).
// Returns the full block sum broadcast to every thread in the block.
__device__ __forceinline__ float hlk_block_sum_f32(float v, float* smem_waves) {
    v = hlk_wave64_sum_f32(v);
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int num_waves = (blockDim.x + 63) >> 6;
    if (num_waves <= 1) {
        return v;
    }
    if (lane_id == 0) {
        smem_waves[wave_id] = v;
    }
    __syncthreads();
    float total = 0.0f;
    if (wave_id == 0) {
        float wv = (lane_id < num_waves) ? smem_waves[lane_id] : 0.0f;
        total = hlk_wave64_sum_f32(wv);
        if (lane_id == 0) {
            smem_waves[0] = total;
        }
    }
    __syncthreads();
    return smem_waves[0];
}

// Multi-wave Wave64 block max reduction (supports blockDim.x up to 1024; smem_waves needs >= 16 floats).
// Returns the full block max broadcast to every thread in the block.
__device__ __forceinline__ float hlk_block_max_f32(float v, float* smem_waves) {
    v = hlk_wave64_max_f32(v);
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int num_waves = (blockDim.x + 63) >> 6;
    if (num_waves <= 1) {
        return v;
    }
    if (lane_id == 0) {
        smem_waves[wave_id] = v;
    }
    __syncthreads();
    if (wave_id == 0) {
        float wv = (lane_id < num_waves) ? smem_waves[lane_id] : -3.402823466e+38f;
        float best = hlk_wave64_max_f32(wv);
        if (lane_id == 0) {
            smem_waves[0] = best;
        }
    }
    __syncthreads();
    return smem_waves[0];
}

// Silicon-verified BW1000 gfx936 Wave64 16x16x16 FP16->FP32 MMAC (AGPR=0, VGPR accumulator).
// For lane = threadIdx.x & 63, r = lane & 15 (0..15), g = lane >> 4 (0..3):
//   va[i] = A[m = r, k = g*4 + i]  (i=0..3, cast via static_cast<_Float16>(__half2float(...)))
//   vb[i] = B[k = g*4 + i, n = r]  (i=0..3)
//   vc[i] accumulates C[m = i*4 + g, n = r]  (100% coalesced row-major store across lanes 0..15!)
__device__ __forceinline__ hlk_f32x4 hlk_mmac_f32_16x16x16_f16(
    hlk_f16x4 va,
    hlk_f16x4 vb,
    hlk_f32x4 vc
) {
    return __builtin_amdgcn_mmac_f32_16x16x16f16(vb, va, vc);
}

__device__ __forceinline__ int hlk_mmac_c_row(int lane, int i) {
    return (i << 2) + (lane >> 4);
}

__device__ __forceinline__ int hlk_mmac_c_col(int lane) {
    return lane & 15;
}

// Exact dual FP16 rounding epilogue for matmul_bias_silu_v1:
// c = half(acc_f32); d = half(float(c) + float(bias_h)); y = half(silu(float(d))).
__device__ __forceinline__ __half hlk_dual_round_bias_silu_f16(float acc_f32, __half bias_h) {
    __half c_h = __float2half_rn(acc_f32);
    float d_f = __half2float(c_h) + __half2float(bias_h);
    __half d_h = __float2half_rn(d_f);
    float df = __half2float(d_h);
    float y_f = df / (1.0f + expf(-df));
    return __float2half_rn(y_f);
}

// Silicon-verified BW1000 gfx936 Wave64 16x16x8 FP32->FP32 MMAC (AGPR=0, VGPR accumulator).
// Exact same 1-hot lane map as 16x16x16f16: for lane = threadIdx.x & 63, r = lane & 15, g = lane >> 4:
//   va[i] = A[m = r, k = g*2 + i]  (i = 0, 1)
//   vb[i] = B[k = g*2 + i, n = r]  (i = 0, 1)
//   vc[i] accumulates C[m = i*4 + g, n = r] (i = 0..3, coalesced row-major store!)
typedef float hlk_f32x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ hlk_f32x4 hlk_mmac_f32_16x16x8_f32(
    hlk_f32x2 va,
    hlk_f32x2 vb,
    hlk_f32x4 vc
) {
    return __builtin_amdgcn_mmac_f32_16x16x8f32(vb, va, vc);
}

__device__ __forceinline__ bool hlk_is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ void hlk_kahan_add_f32(float& sum, float& comp, float val) {
    float y = val - comp;
    float t = sum + y;
    comp = (t - sum) - y;
    sum = t;
}

__device__ __forceinline__ double hlk_wave64_sum_f64(double v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

__device__ __forceinline__ double hlk_block_sum_f64(double v, double* smem_waves) {
    v = hlk_wave64_sum_f64(v);
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int num_waves = (blockDim.x + 63) >> 6;
    if (num_waves <= 1) {
        return v;
    }
    if (lane_id == 0) {
        smem_waves[wave_id] = v;
    }
    __syncthreads();
    if (wave_id == 0) {
        double wv = (lane_id < num_waves) ? smem_waves[lane_id] : 0.0;
        double total = hlk_wave64_sum_f64(wv);
        if (lane_id == 0) {
            smem_waves[0] = total;
        }
    }
    __syncthreads();
    return smem_waves[0];
}
#endif
"""


def synthesize_candidate_files(portfolio: MultiShapePortfolio) -> dict[str, bytes]:
    """Synthesize a CandidateStore-compatible multi-shape HIP bundle (.py/.h/.hip only)."""
    files: dict[str, bytes] = {}
    g0_normalized = portfolio.g0_source_py.replace("\r\n", "\n")
    if not g0_normalized.endswith("\n"):
        g0_normalized += "\n"
    files["g0_fallback.py"] = g0_normalized.encode("utf-8")
    files["include/hip_shape_abi.h"] = HIP_SHAPE_ABI_HEADER.encode("utf-8")

    variants_meta: dict[str, dict[str, Any]] = {}
    for rid, variant in sorted(portfolio.variants.items()):
        if not _SAFE_IDENT.fullmatch(rid):
            raise ValueError(f"invalid regime_id for kernel file: {rid!r}")
        rel_path = f"kernels/{rid}.hip"
        src = variant.hip_source.replace("\r\n", "\n")
        if not src.endswith("\n"):
            src += "\n"
        files[rel_path] = src.encode("utf-8")
        variants_meta[rid] = {
            "hip_file": rel_path,
            "primitive_id": variant.primitive_id,
            "round_index": variant.round_index,
            "launch_spec": variant.launch_spec.to_dict(),
        }

    meta_obj = {
        "schema_version": 1,
        "task_key": portfolio.task_key,
        "task_hash": portfolio.task_hash,
        "shape_spec_version": portfolio.shape_spec_version,
        "g0_candidate_id": portfolio.g0_candidate_id,
        "axes": list(portfolio.abi.axes),
        "arity": len(portfolio.abi.args),
        "regime_mode": portfolio.regime_mode,
        "custom_splits": list(portfolio.custom_splits),
        "variants": variants_meta,
    }
    config_py = (
        '"""Auto-generated multi-shape HIP portfolio metadata (read-only)."""\n'
        f"PORTFOLIO_META = {pprint.pformat(meta_obj, width=100, sort_dicts=True)}\n"
    )
    files["hip_portfolio_config.py"] = config_py.encode("utf-8")

    generated_py = '''"""Auto-generated multi-shape HIP candidate dispatcher.

Routes any known or unseen geometry through BW1000 geometric shape regimes:
- Optimized regimes compile and launch their macro-parametric `.hip` kernel.
- Untouched regimes delegate verbatim to frozen `g0_fallback.py`.
"""
from pathlib import Path

from . import g0_fallback
from .hip_portfolio_config import PORTFOLIO_META


def build(*dims, block=256, threads=128):
    from optimization.hip_multishape import HIPLaunchSpec, classify_operator_shape

    task_key = PORTFOLIO_META["task_key"]
    route = classify_operator_shape(
        task_key,
        dims,
        custom_splits=PORTFOLIO_META["custom_splits"],
        regime_mode=PORTFOLIO_META.get("regime_mode", "prior"),
    )
    variant_meta = (
        PORTFOLIO_META["variants"].get(route["regime_id"])
        or PORTFOLIO_META["variants"].get("__default__")
    )
    if variant_meta is None:
        return g0_fallback.build(*dims, block=block, threads=threads)

    from optimization.hip_compiler import build_live_hip_callable
    from optimization.hip_seed_extractor import build_task_abi_contract

    bundle_root = Path(__file__).resolve().parent
    hip_source = (bundle_root / variant_meta["hip_file"]).read_text(encoding="utf-8")
    launch_spec = HIPLaunchSpec.from_dict(variant_meta["launch_spec"])
    abi = build_task_abi_contract(task_key)
    return build_live_hip_callable(
        abi=abi,
        dims=dims,
        hip_source=hip_source,
        launch_spec=launch_spec,
        include_dirs=[bundle_root / "include"],
    )
'''
    files["generated.py"] = generated_py.encode("utf-8")
    return files


def register_portfolio_bundle(
    store: Any,
    portfolio: MultiShapePortfolio,
    *,
    shape_spec: str | Path | None = None,
) -> Any:
    """Persist a MultiShapePortfolio into CandidateStore via its official register() API."""
    import tempfile

    files = synthesize_candidate_files(portfolio)
    include = [name for name in sorted(files) if name != "generated.py"]
    spec_arg = str(shape_spec) if shape_spec is not None else "configs/thesis_dev_v2_shapes.json"
    with tempfile.TemporaryDirectory(prefix="hlk_hip_stage_") as staging:
        stage_root = Path(staging)
        for rel, data in files.items():
            dest = stage_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        return store.register(
            portfolio.task_key,
            stage_root,
            "generated.py",
            include=include,
            shape_spec=spec_arg,
        )


def initialize_portfolio_from_generated_hip(
    task_key: str,
    abi: ABIContract,
    c0_variant: HIPRegimeVariant,
    *,
    shape_spec: str | Path | None = None,
    regime_mode: str = "prior",
) -> MultiShapePortfolio:
    """Create a pure-HIP Round-0 MultiShapePortfolio anchored on Agent-generated `candidate_0`.

    Zero dependency on frozen TileLang G0: `c0_variant` is stored under `__default__` so
    every unpromoted regime and every unseen holdout shape executes the generated HIP kernel.
    """
    if regime_mode not in ("prior", "single"):
        raise ValueError(f"unsupported regime_mode: {regime_mode!r}; expected 'prior' or 'single'")
    spec_version = "thesis-dev-v2-shapes"
    if shape_spec:
        sp_path = Path(shape_spec)
        if sp_path.is_file():
            spec_version = str(json.loads(sp_path.read_text(encoding="utf-8")).get("spec_version") or spec_version)
        elif "holdout" in str(shape_spec):
            spec_version = "paired-agent-holdout-v1"
    default_var = HIPRegimeVariant(
        regime_id="__default__",
        hip_source=c0_variant.hip_source,
        launch_spec=c0_variant.launch_spec,
        primitive_id=c0_variant.primitive_id or "generated_c0_from_scratch",
        parent_regime_source="from_scratch",
        round_index=0,
    )
    no_fallback_py = (
        '"""From-scratch HIP-Forge v6 portfolio (no TileLang G0 fallback)."""\n'
        "def build(*dims, block=256, threads=128):\n"
        '    raise RuntimeError("No TileLang G0 fallback in from-scratch HIP-Forge v6 mode")\n'
    )
    return MultiShapePortfolio(
        task_key=task_key,
        task_hash=abi.task_hash,
        shape_spec_version=spec_version,
        g0_candidate_id="generated_c0_from_scratch",
        g0_source_py=no_fallback_py,
        abi=abi,
        variants={"__default__": default_var},
        custom_splits=(),
        regime_mode=regime_mode,
    )
