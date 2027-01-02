"""A sealed HIP portfolio for public geometry extension. No model calls, tuning or timing selection."""
from __future__ import annotations

import math
import subprocess

from agent.hip_forge_generation import digest
from agent.hip_forge_runtime import require
from optimization.hip_multishape import HIPLaunchSpec, HIPRegimeVariant, classify_operator_shape
from optimization.hip_seed_extractor import build_task_abi_contract
from optimization.hip_v7_preflight import preflight_hip_variant_v7
from optimization.shape_registry import task_shapes
from runner.task_registry import get_task_adapter
from optimization.hip_forge_stream import cyclic_order, parallel_order, stream_variant


def delivery_floor():
    from optimization.shape_registry import load_shape_spec, PUBLIC_SHAPE_SPEC_VERSION
    return .5 if load_shape_spec()["spec_version"]==PUBLIC_SHAPE_SPEC_VERSION else 1.


def generalization(speeds, expected):
    require(type(expected) is int and expected>0, "empty panel")
    valid = [v for v in speeds if type(v) in (float,int) and math.isfinite(v) and v>0]
    return dict(expected=expected, timed=len(valid), minimum=min(valid,default=None),
                safe=len(valid)==len(speeds)==expected and expected>0 and min(valid)>=.5,
                fast_1=sum(v>=1 for v in valid)/expected, fast_1_5=sum(v>=1.5 for v in valid)/expected,
                disasters=sum(v<.5 for v in valid))


def extra_shapes(key):
    """Public synthetic geometry panel. Exclude duplicates of the development domain."""
    old = task_shapes(key)
    axes = tuple(old[0]["axes"])
    tests = {
        ("N",): [(3073,), (65528,), (65536,), (1048583,), (3145728,), (12582912,), (16777219,)],
        ("M","N"): [(19,255), (127,1000), (513,1024), (192,2053), (128,16384), (64,32768), (511,4096)],
        ("T","I"): [(3,1031), (33,1016), (129,1024), (193,2051), (64,16384), (32,32768), (1025,4096)],
        ("B","S","D"): [(1,31,33), (3,65,64), (2,127,80), (1,193,96),
                        (4,255,64), (2,385,127), (1,768,128)],
        ("M","N","K"): [(63,256,255), (128,504,512), (264,512,1024), (511,1025,1031),
                        (768,1536,1024), (1024,2048,2048), (1536,1024,1024)],
    }
    occupied = {tuple(r["values"]) for r in old}
    pool = tests.get(axes, [tuple([64]*(len(axes)-1)+[n]) for n in (255,512,1000,2053,4096,16384,32768)])
    return [dims for dims in pool if dims not in occupied]


def static_failure(elf, block, dynamic):
    fields = ("wavefront_size","max_flat_workgroup_size","vgpr_spill_count","sgpr_spill_count",
              "group_segment_fixed_size")
    if not elf or any(type(elf.get(k)) is not int or elf[k] < 0 for k in fields):
        return "unknown_elf"
    if elf["vgpr_spill_count"] or elf["sgpr_spill_count"]:
        return "spill"
    if dynamic < 0 or elf["group_segment_fixed_size"] + dynamic > 64*1024:
        return "lds"
    if (len(block) != 3 or min(block) < 1 or block[2] > 64 or elf["wavefront_size"] != 64
            or math.prod(block)%64 or math.prod(block) > min(1024, elf["max_flat_workgroup_size"])):
        return "block"
    return None


def geometry_failure(elements, byte_extent, sensitive_terms, compensated):
    # A cast seen in one expression is insufficient proof of end-to-end 64-bit addressing.
    if max(elements,byte_extent) > 2**31-1:
        return "index_range"
    if sensitive_terms > 8192 and not compensated:
        return "long_reduction"
    return None


def pack(portfolio, safe, context, candidate, origin):
    require(portfolio.abi == safe.abi and portfolio.task_hash == context["task_hash"]
            and portfolio.task_key == context["task_key"] and origin in ("C0","B"), "foreign safety package")
    default = safe.variants["__default__"]
    require(origin != "B" or portfolio.variants["__default__"] == default, "wrong fallback")
    variants={r:v.to_dict() for r,v in portfolio.variants.items()}
    require("__stream__" not in variants,"reserved recovery key")
    allow_recovery = context.get("arm", "M") in ("M","S")
    stream = stream_variant(safe.abi,get_task_adapter(safe.task_key).task.reference.reference) if allow_recovery else None
    if stream:
        variants["__stream__"]=stream.to_dict()
    retry=cyclic_order(default) if allow_recovery else None
    recovery=retry.to_dict() if retry else None
    parallel=parallel_order(default,safe.abi) if retry and context.get("arm") in ("M","S") else None
    extra={"parallel_recovery":parallel.to_dict()} if parallel else {}
    return dict(version="public-reload-v3" if parallel else "public-reload-v2",context=context,candidate=candidate,origin=origin,
                variants=variants,safety=default.to_dict(),numeric_recovery=recovery,
                recovery_sha256=digest([safe.abi.task_hash,variants.get("__stream__"),recovery,*extra.values()]),**extra,
                splits=list(portfolio.custom_splits),mode=portfolio.regime_mode,
                route_sha256=digest([portfolio.regime_mode,portfolio.custom_splits]),
                formal_performance_eligible=False)


def unpack(item):
    variant = HIPRegimeVariant(item["regime_id"],item["hip_source"],HIPLaunchSpec.from_dict(item["launch_spec"]),
                               item["primitive_id"],item["parent_regime_source"],item["round_index"])
    require(variant.source_sha256 == item["source_sha256"],"sealed source drift")
    return variant


def build_shape(abi, variant, dims):
    from optimization.hip_compiler import build_live_hip_callable
    from runner.compiler import graph_record
    fn = build_live_hip_callable(abi=abi,dims=dims,hip_source=variant.hip_source,launch_spec=variant.launch_spec)
    require(fn.__hcu_launch_backend__ == "prepared", "unprepared launch")
    return fn, graph_record(fn.__hcu_device_graph__)


def dispatch(data, stamp, context, dims, *, build=build_shape, check, tensor_sizes=None, stream_only=False):
    """The callback can only approve correctness. Timing starts after this function returns."""
    require(digest(data) == stamp and data["context"] == context and data["version"] in ("public-reload-v1","public-reload-v2","public-reload-v3")
            and data["route_sha256"] == digest([data["mode"],data["splits"]]),"unbound portfolio or route")
    key = context["task_key"]
    abi = build_task_abi_contract(key)
    require(abi.task_hash == context["task_hash"],"changed contract")
    task = get_task_adapter(key).task
    geom = classify_operator_shape(key,dims,custom_splits=data["splits"],regime_mode=data["mode"])
    variants = data["variants"]
    rid = geom["regime_id"]
    candidates = []
    if rid in variants:
        candidates.append(("route",variants[rid]))
    reviewed = data["version"]!="public-reload-v1"
    extra = [data["parallel_recovery"]] if data["version"]=="public-reload-v3" else []
    recovery = data.get("numeric_recovery") if reviewed else None
    if reviewed:
        require(data["recovery_sha256"]==digest([abi.task_hash,variants.get("__stream__"),recovery,*extra]),
                "changed recovery evidence")
    # Try the sealed parallel variant before C0 only after a routed ELF spill.
    # Its normal post-B position remains available for numerical recovery.
    if extra and rid in variants and context.get("arm") in ("M","S"):
        candidates.append(("route_spill",extra[0]))
    if "__stream__" in variants and (not reviewed or dims[-1]>8192 or rid in variants):
        candidates.append(("stream",variants["__stream__"]))
    candidates.extend([(data["origin"],variants["__default__"]),("B",data["safety"])])
    if recovery:
        if extra:
            candidates.append(("parallel_recovery",extra[0]))
        candidates.append(("numeric_recovery",recovery))
    if stream_only:
        require(reviewed and "__stream__" in variants,"missing sealed stream")
        candidates = [("stream",variants["__stream__"])]
    if tensor_sizes is None:
        # Product is a conservative upper bound for the supported dense tensor layouts.
        tensor_sizes = (math.prod(dims),math.prod(dims)*4)
    layout = getattr(task.reference,"tensor_layout",{})
    sensitive = task.row_output or bool(layout.get("reduction_axes")) or (
        len(task.dimensions) > 1 and min(task.atol, task.rtol) <= 1e-5)
    terms = dims[-1] if sensitive else 0
    trace, seen = [], set()
    for label, item in candidates:
        if label == "route_spill":
            if not trace or trace[-1]["path"] != "route" or trace[-1]["reason"] != "spill":
                continue
            label = "parallel_recovery"
        elif label in ("numeric_recovery","parallel_recovery") and not any(
                t["source"]==data["safety"]["source_sha256"] and t["reason"]=="numeric_failure" for t in trace):
            continue
        variant = unpack(item)
        identity = digest([variant.source_sha256,item["launch_spec"]])
        if identity in seen:
            continue
        seen.add(identity)
        row = dict(path=label,regime=rid,variant=identity,source=variant.source_sha256,reason=None)
        trace.append(row)
        trusted = reviewed and label=="stream" and variant.primitive_id=="compensated_map_fold"
        row["reason"] = geometry_failure(*tensor_sizes,terms,trusted or identity == digest(
            [data["safety"]["source_sha256"],data["safety"]["launch_spec"]]))
        if row["reason"]:
            continue
        try:
            resolved = variant.launch_spec.resolve_for_dims(abi.axes,dims,len(abi.args))
            gate = preflight_hip_variant_v7(abi,variant,[dict(values=list(dims),axes=list(abi.axes))],
                                            custom_splits=data["splits"])
            if not gate.passed:
                row.update(reason="gate0",errors=gate.errors)
                continue
            kernel, graph = build(abi,variant,dims)
        except (ValueError,RuntimeError,OverflowError,subprocess.TimeoutExpired) as exc:
            row.update(reason="compile_or_launch",error=str(exc)[-400:])
            continue
        row.update(graph=graph,reason=static_failure(graph.get("resources"),resolved["block"],resolved["shared"]))
        if row["reason"]:
            continue
        row["checks"] = check(kernel)
        if row["checks"]["passed"] is True:
            return kernel, trace
        row["reason"] = "numeric_failure"
    return None, trace
