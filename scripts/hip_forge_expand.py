"""Reload sealed source on public, synthetic geometries only. Never call a planner."""
from __future__ import annotations

import math
from pathlib import Path

from agent.hip_forge_generation import digest, save
from agent.hip_forge_runtime import read, require, restore, sha
from optimization.hip_forge_envelope import dispatch, extra_shapes, pack, generalization, delivery_floor
from optimization.hip_geometry_routing import verify_routes
from optimization.hip_safe_baseline import SPEC
from runner.task_registry import get_task_adapter
from runner.contract import ROOT


def reload_store(root, ctx, stamp, repo=ROOT):
    """Only the independent expansion evaluator can consume a pilot's final package."""
    from optimization.candidates import CandidateStore
    from agent.hip_forge_protocol import stem
    source = root.parents[2]
    suffix = {("M2","off"):"HW",("M","selective"):"M-selective"}.get((ctx["arm"],ctx["thinking"]))
    require(source.parent==repo.parent.parent and source!=repo.parent
            and suffix and root==source/"observations/q07"/(stem(ctx["task_key"],ctx["index"])+suffix)
            and read(root/"result.json")["context"]==ctx
            and ctx["commit"]==read(source/"deployment.json")["commit"]
            and sha(root/"result.json")==stamp, "unbound pilot reload")
    return CandidateStore(source/"repo/results/source_candidates")


def seal(engine, safety, start, context, out):
    """Bind the package to its actual terminal reload, including the route tree and fallback."""
    root = Path(start).resolve(strict=True)
    run = read(root/"result.json")
    ctx, result = run["context"],run["initial"]
    pin = context.get("reload_hw_sha256")
    if pin is not None:
        store = reload_store(root,ctx,pin)
        origin = ctx.get("p0","C0")
    else:
        require(ctx.get("arm") in ("M","K","F","S") and ctx["commit"]==context["commit"],
                "foreign mainline search")
        store, origin = engine.store, ctx["p0"]
    from agent.hip_forge_checkpoint import verify_record
    seal_pin = verify_record(root,run,"search")
    require(ctx == read(root/"context.json") and ctx.get("planner") == "hw_bottleneck"
            and result["origin"] == origin
            and all(ctx[k] == context[k] for k in ("pci","task_key","task_hash","shape_set_sha256"))
            and run["within_budget"] and (not seal_pin or pin is None), "foreign search")
    marker = Path(result["selected"]).resolve(strict=True)
    require(marker.is_relative_to(root), "wrong terminal marker")
    selected, prev = restore(marker,store,context=ctx,read_only=True,allow_assisted=origin=="B")
    last = result["final"]
    require(last["status"] == "provisional_pass" and last["pci"] == ctx["pci"]
            and last["candidate_id"] == prev["candidate_id"] and sha(last["report"]) == last["report_sha256"]
            and verify_routes(selected,read(last["report"])) == verify_routes(selected,read(prev["report"])),
            "unverified terminal graph")
    data = pack(selected,safety,ctx,last["candidate_id"],origin)
    ready = result["release"] and min(last["wall"].values()) >= (1 if pin else delivery_floor())
    require((pin is not None and "delivery_ready" not in result) or result["delivery_ready"] == ready,
            "invalid performance floor")
    data.update(search=sha(root/"result.json"), source_verified=result["release"],
                evaluator_commit=context["commit"],
                delivery_ready=ready)
    if "__stream__" in data["variants"]:
        # Recovery belongs to the independent evaluation, never to any role or promotion.
        from optimization.shape_registry import task_shapes
        from time import monotonic
        begin = monotonic()
        checks = [evaluate_shape(data,digest(data),ctx,tuple(r["values"]),stream_only=True)
                  for r in task_shapes(ctx["task_key"])]
        review = dict(checks=checks,seconds=monotonic()-begin,model_calls=0,builds=len(checks),
                      passed=all(c["correct"] for c in checks))
        save(out/"stream-review.json",review)
        data["stream_review"]=sha(out/"stream-review.json")
        if not review["passed"]:
            del data["variants"]["__stream__"]
            data["recovery_sha256"]=digest([ctx["task_hash"],None,data["numeric_recovery"]])
    save(out/"package.json",data)
    save(out/"binding.json",dict(package=digest(data),route=data["route_sha256"],parent=sha(marker)))
    return ctx,digest(data)


def evaluate_shape(data, stamp, ctx, dims, *, stream_only=False):
    import torch
    from runner.timing import benchmark_weekly_pair
    from runner.weekly import check_call, check_lifecycle, make_timed_calls, tensor_hash

    adapter = get_task_adapter(ctx["task_key"])
    task = adapter.task
    _, policy = adapter.load_contract("all",shape_spec=SPEC)
    tolerance = {k:policy["tolerance"][k] for k in ("atol","rtol")}
    row = dict(zip(task.dimensions,dims,strict=True))
    def inputs(pattern,seed):
        return tuple(x.to("cuda") for x in task.reference.make_inputs(dict(row,pattern=pattern,seed=seed)))
    first = inputs("uniform",2026)
    length = math.prod(task.output_shape(first))
    extent = max(length*torch.empty((),dtype=getattr(torch,task.output_dtype)).element_size(),
                 *(t.numel()*t.element_size() for t in first))
    sizes = max(length,*(t.numel() for t in first)),extent

    def check(kernel):
        def invoke(*xs):
            y = torch.full(task.output_shape(xs),float("nan"),device=xs[0].device,dtype=getattr(torch,task.output_dtype))
            kernel(*xs,y)
            return y
        checks = []
        for pattern,seed in (("uniform",2026),("uniform",2027),("tail_probe",2026),("zeros",2026)):
            sample = first if pattern == "uniform" and seed==2026 else inputs(pattern,seed)
            result = check_call(task,invoke,sample,**tolerance)
            checks.append(dict(pattern=pattern,seed=seed,input_hash=tensor_hash(*sample),result=result))
            if result["status"] != "provisional_pass":
                return dict(passed=False,observations=checks)
        life = check_lifecycle(task,invoke,first,**tolerance)
        return dict(passed=life["status"]=="provisional_pass",observations=checks,lifecycle=life)

    kernel, trace = dispatch(data,stamp,ctx,dims,check=check,tensor_sizes=sizes,stream_only=stream_only)
    summary = dict(dims=list(dims),attempts=trace,correct=kernel is not None,wall_speedup=None)
    if kernel is not None and not stream_only:
        pair = make_timed_calls(task,{task.shape_key(row):kernel},row,first)
        timing = benchmark_weekly_pair(*pair)
        summary.update(timing=timing,wall_speedup=timing["wall_speedup"],selected=trace[-1]["path"])
    return summary


def expand(engine, safety, start, context, out):
    import torch
    ctx, stamp = seal(engine,safety,start,context,out)
    data = read(out/"package.json")
    rows = []
    with torch.inference_mode():
        for i,dims in enumerate(extra_shapes(ctx["task_key"])):
            result = evaluate_shape(data,stamp,ctx,dims)
            save(out/f"geometry-{i+1:02d}.json",result)
            rows.append({k:v for k,v in result.items() if k not in ("attempts","timing")})
    require(5<=len(rows)<=8 and digest(read(out/"package.json"))==stamp, "public coverage or route changed")
    below = sum(row["correct"] and row["wall_speedup"]<1 for row in rows)
    metrics = generalization([r["wall_speedup"] for r in rows],len(rows))
    return dict(origin="sealed_expansion",sealed=stamp,route=data["route_sha256"],model_requests=0,
                metrics=metrics, stream_hits=sum(r.get("selected")=="stream" for r in rows),
                rows=rows,below=below,correct=sum(r["correct"] for r in rows),
                delivery_ready=metrics["safe"] and all(r["correct"] for r in rows))
