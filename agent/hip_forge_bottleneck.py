"""Evidence and physical hypotheses for one device launch. No routing or promotion policy."""
from __future__ import annotations

from collections import defaultdict
import json
import math
import operator
from pathlib import Path
import re


def _hardware():
    path = Path(__file__).resolve().parents[1] / "configs/hip_multishape_regimes_v1.json"
    cfg = json.loads(path.read_text(encoding="utf8"))["hardware_microarch"]
    return {k: cfg[k] for k in (
        "arch", "compute_units", "wavefront_size", "max_threads_per_block",
        "lds_bytes_per_block", "lds_bytes_per_cu", "simds_per_cu", "max_waves_per_cu",
        "max_waves_per_simd", "vgpr_max", "vgpr_granule", "vgpr_occupancy_ladder",
        "sgpr_max", "sgpr_per_simd", "sgpr_granule")}


HARDWARE = _hardware()
# Screening heuristics only. These never participate in correctness or promotion.
THRESHOLDS = dict(tail_waste_pct=25, resident_pct=25, effective_pct=50, stall_pct=50,
                  launch_multiple=1.5, active_lanes_pct=50, short_barrier_multiple=2, traffic_multiple=1.5)
ELF = ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count",
       "group_segment_fixed_size", "private_segment_fixed_size", "max_flat_workgroup_size",
       "wavefront_size", "s_barrier_count")
ACTIONS = {
    "cu_underfilled": {
        "more_blocks": "Reduce tile size or distribute independent work over more blocks. Balance reuse.",
        "partition_work": "Partition disjoint outputs only. At the output limit, reduce latency within each block."},
    "resource_pressure": {
        "trim_live_state": "Reduce per-thread caching, unrolling, tile size or live prefetch depth.",
        "shrink_lds": "Stage smaller tiles or fewer buffers. Check the next image for spills."},
    "memory_or_coalescing_bound": {
        "coalesce": "Remap adjacent lanes to adjacent addresses. Widen aligned loads with a safe tail.",
        "reuse": "Reduce redundant traffic with register/LDS reuse within the resource envelope."},
    "compute_or_pipeline_bound": {
        "overlap": "Overlap independent arithmetic and loads via prefetch, unrolling or double buffering.",
        "arithmetic": "Use higher-throughput instructions if the precision contract permits them."},
    "sync_or_launch_bound": {
        "pack_short_work": "Pack independent short work in a block and reduce inactive lanes.",
        "localize": "Minimize barriers or use wave-local communication when dependencies allow it."},
}


def action_menu(tags, *, reduction=None):
    """A split of a reduction is distinct from routing independent geometry groups."""
    menu = {tag: dict(ACTIONS[tag]) for tag in tags}
    if ("cu_underfilled" in menu and reduction and reduction.get("parallel_merge_legal") is True
            and reduction.get("precision_verified") is True
            and reduction.get("axis_extent", 0) >= 2 * HARDWARE["wavefront_size"]
            and 0 <= reduction.get("merge_us", -1) < reduction.get("recoverable_us", 0)):
        menu["cu_underfilled"]["split_k"] = "Partition the long reduction and recheck merge cost and accuracy."
    return menu


def source_traits(source):
    """Lexical opportunities only. A type in an inactive branch is not a device event."""
    from optimization.hip_gfx936_library import _strip_cpp_comments_and_strings
    code = _strip_cpp_comments_and_strings(source)
    return {"wide_types": sorted(set(re.findall(r"\b(?:u?int[24]|float[24]|__half2|double2)\b", code))),
            "block_sync": bool(re.search(r"\b(?:__syncthreads|hlk_block_\w+)\s*\(", code)),
            "wave_ops": bool(re.search(r"\b(?:__shfl\w*|hlk_wave\w+)\s*\(", code))}


def packet_cost(work, *, threads_per_row, vec_width):
    """Uniform row assignment, full vector packets only. The scalar tail is separate."""
    terms = work.get("terms_per_result")
    count = terms // vec_width if terms else None
    passes = math.ceil(count/threads_per_row) if count is not None else None
    pitches = work.get("row_pitch_bytes")
    return {"waves_per_result": math.ceil(threads_per_row / HARDWARE["wavefront_size"]),
            "packet_iterations": passes,
            "packet_lane_fill_pct": round(100*count/(passes*threads_per_row), 1) if passes else None,
            "tail_elements": terms % vec_width if terms else None,
            "row_pitch_aligned_16B": all(p % 16 == 0 for p in pitches) if pitches else None}


def tile_costs(outputs, domains):
    """Analytical full tiles before edge masks. Never treat fragments as VGPRs."""
    from itertools import product
    if (not outputs or not all(shape and len(shape) == 2 for shape in outputs)
            or not all(domains.get(k) for k in ("bm", "bn", "wm", "wn"))):
        return {}
    waves = sorted({i*j for i, j in product(domains["wm"], domains["wn"])})
    grids, slots = {}, {}
    for h, w in product(domains["bm"], domains["bn"]):
        key = f"{h}/{w}"
        grids[key] = [math.ceil(m/h)*math.ceil(n/w) for m, n in outputs]
        slots[key] = [h*w/(x*HARDWARE["wavefront_size"]) for x in waves]
    return dict(tile_order="bm/bn", grid_blocks=grids, waves_per_block=waves, output_slots_per_lane=slots)


def logical_work(reference, inputs):
    """Count logical tensor traffic and arithmetic on a public reference FX graph, on meta only.

    FMA counts as two FLOPs. Each scalar transcendental counts as one equivalent
    operation. Casts and views cost zero mathematical FLOPs. Unknown math invalidates
    the whole FLOP estimate, while exact tensor bytes remain available.
    """
    import torch
    from torch.fx.passes.shape_prop import ShapeProp

    if not all(x.is_meta for x in inputs):
        raise ValueError("tensor metadata only")
    fallback = []
    try:
        graph = torch.fx.symbolic_trace(reference)
        result = ShapeProp(graph).propagate(*inputs)
        nodes = graph.graph.nodes
    except (RuntimeError, TypeError, ValueError, AttributeError, KeyError, IndexError,
            torch.fx.proxy.TraceError) as exc:
        # Tensor metadata may still be fully determined without a traceable Python branch.
        result = reference(*inputs)
        nodes = ()
        fallback.append(type(exc).__name__)
    tensors = (*inputs, result)
    pitches = [x.stride(-2)*x.element_size() for x in tensors if x.ndim >= 2 and x.shape[-1] > 1]
    strided = any(x.stride(-1) != 1 for x in tensors if x.ndim and x.shape[-1] > 1)
    misaligned = any((x.storage_offset()*x.element_size()) % 16 for x in tensors)
    read = sum(x.numel()*x.element_size() for x in inputs)
    write = result.numel()*result.element_size()
    ops, precision = defaultdict(int), set()
    unknown, reductions, nonnegative = fallback, [], set()
    for node in nodes:
        if node.op in ("placeholder", "output"):
            continue
        name = getattr(node.target, "__name__", node.target)
        if (name in ("square", "exp", "relu", "sqrt", "rsqrt", "sigmoid")
                or name == "mul" and node.args[0] is node.args[1]
                or name in ("half", "float", "to", "reshape", "view", "contiguous")
                and node.args[0] in nonnegative):
            nonnegative.add(node)
        if name in ("half", "float", "to", "type_as", "reshape", "view", "contiguous"):
            continue
        out = node.meta.get("tensor_meta")
        if name in ("getattr","getitem") and getattr(node.args[0].target,"__name__",node.args[0].target) in ("max","min"):
            continue
        if name in ("max","min") and isinstance(out,tuple) and not hasattr(out,"shape"):
            out=out[0]
        if not hasattr(out,"shape"):
            unknown.append(str(name))
            continue
        n = math.prod(out.shape)
        if out.dtype.is_floating_point:
            precision.add(out.dtype)
        if name in (operator.matmul.__name__, "mm", "bmm"):
            cost = 2*n*node.args[0].meta["tensor_meta"].shape[-1]
        elif name in ("min","max") and len(node.args)>1 and hasattr(node.args[1],"meta"):
            cost = n
        elif name == "log_softmax":
            axis = node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else None)
            if type(axis) is not int or not out.shape[axis]:
                unknown.append(str(name))
                continue
            width = out.shape[axis]
            # Shift by maximum, exponentiate, reduce and subtract the log.
            rows = n // width
            cost = 5*n - rows
            reductions.append((rows, width, False))
        elif name in ("sum", "mean", "amax", "amin", "max", "min", "var"):
            size = math.prod(node.args[0].meta["tensor_meta"].shape)
            # Analytical equivalents. Variance uses a two-pass mean and squared deviations.
            cost = 4*size if name == "var" else size if name == "mean" else size-n
            if n and size > n and size % n == 0:
                reductions.append((n, size // n, node.args[0] not in nonnegative))
        elif name in ("add", "sub", "mul", "div", "truediv", "neg", "exp", "square", "rsqrt", "sqrt",
                      "reciprocal", "relu", "sigmoid", "silu"):
            cost = n * {"sigmoid": 3, "silu": 4}.get(name, 1)
        elif name in ("tanh","erf","gelu","pow","clamp","where","sin","cos","log","abs",
                      "lt","le","gt","ge","eq","ne","minimum","maximum","masked_fill"):
            # One logical selection/comparison per element. GELU is the erf formulation.
            cost = n * {"gelu":5,"clamp":2}.get(name,1)
        else:
            unknown.append(str(name))
            continue
        ops[str(name)] += cost
    dtype = {torch.float32: "fp32", torch.float16: "fp16"}.get(next(iter(precision))) if len(precision) == 1 else None
    # A broadcast consumer may have many more elements than the distinct statistics it needs.
    # Count independent units without duplicating that work. Multiple reductions are ambiguous.
    results, terms, risk = reductions[0] if len(reductions) == 1 and not unknown else (None, None, None)
    units = None if reductions or unknown else result.numel()
    if results:
        units = min(results, result.numel())
    eligible = all(p % 16 == 0 for p in pitches) if pitches else None
    if strided or misaligned:
        eligible = False
    return {"logical_bytes": read+write, "logical_input_bytes": read, "logical_output_bytes": write,
            "output_elements": result.numel(), "output_shape": list(result.shape), "independent_work_items": units,
            "cancellation_possible": risk,
            "reduction_results": results, "terms_per_result": terms, "flops": None if unknown else sum(ops.values()),
            "arithmetic": dtype, "flop_terms": dict(ops), "unsupported": unknown,
            "row_pitch_bytes": pitches, "strided_last_axis": strided, "aligned_vec_eligible": eligible}


def workloads(reference, input_names, cases):
    """Once per run. No tensor values, patterns, seeds or paths enter a proposal."""
    import torch
    result = {}
    for row in cases:
        if row.get("pattern") != "uniform" or row["shape_id"] in result:
            continue
        try:
            meta = torch.load(row["file"], map_location="meta", mmap=True, weights_only=True)
            work = logical_work(reference, tuple(meta[k] for k in input_names))
        except (OSError, TypeError, KeyError, AttributeError, RuntimeError, ValueError, IndexError) as exc:
            work = {"unavailable": type(exc).__name__}
        result[row["shape_id"]] = work
    return result


def pmc_extras(text, call, kernel_us):
    """Supplement only the same hipprof base sample already paired by attach()."""
    from optimization.hip_isa_pmc import _parse_float, _parse_int, _parse_pmc_blocks
    sample = next((s for s in _parse_pmc_blocks(text) if s["kernel_name"] == call["symbol"]), None)
    if not sample:
        return {}
    duration = _parse_float(sample.get("kernel time"))
    threads = math.prod(call["block"])
    if (duration is None or round(duration*1e6, 3) != kernel_us
            or _parse_int(sample.get("work group size")) != threads
            or _parse_int(sample.get("grid size")) != math.prod(call["grid"])*threads):
        return {}
    fields = {"processed_alu_instructions_pct": "processed ALU instructions",
              "lds_bank_conflict_pct": "shared memory bank conflict",
              "l1_active_pct": "L1 cache unit is active",
              "l2_write_stall_pct": "L2 cache write unit is stalled"}
    return {name: _parse_float(sample[key]) for name, key in fields.items()
            if "%" in sample.get(key, "") and _parse_float(sample[key]) is not None}


def matched_metrics(group, row):
    # attach() additionally checks the PCI and image against the live receipt.
    sample = group.get("same_graph_initial_pmc")
    if sample and sample["shape_id"] == row["shape"] and sample["graph"] == row["graph"]:
        return sample.get("metrics") or {}
    return {}


def _residency(static, threads, shared, hw):
    """Upper bound only. Round to whole workgroups after applying per-SIMD limits."""
    waves = math.ceil(threads / hw["wavefront_size"])
    caps = {"block": hw["max_waves_per_cu"]}
    vgpr, sgpr = static.get("vgpr_count"), static.get("sgpr_count")
    fixed = static.get("group_segment_fixed_size")
    if vgpr:
        caps["vgpr"] = next((r["waves_per_cu"] for r in hw["vgpr_occupancy_ladder"]
                             if vgpr <= r["max_vgpr"]), None)
    if sgpr:
        alloc = math.ceil(sgpr / hw["sgpr_granule"]) * hw["sgpr_granule"]
        caps["sgpr"] = min(hw["max_waves_per_simd"], hw["sgpr_per_simd"] // alloc) * hw["simds_per_cu"]
    if fixed is not None and shared is not None and fixed + shared > 0:
        caps["lds"] = (hw["lds_bytes_per_cu"] // (fixed + shared)) * waves
    valid = {k: v for k, v in caps.items() if v is not None}
    if len(valid) == 1 and (not vgpr or not sgpr or fixed is None or shared is None):
        return None, None
    limited = min(valid, key=valid.get)
    bound = valid[limited] // waves * waves
    return (bound, limited) if bound else (None, None)


def bottleneck_profile(row, work, calibration, pmc):
    """Per-shape hypotheses. Every numeric observation is grouped by provenance."""
    metrics = {k: {} for k in ("measured", "static_elf", "analytical_roofline", "unknown")}
    evidence = {}
    def add(source, key, value):
        if value is None or isinstance(value, float) and not math.isfinite(value):
            source, value = "unknown", None
        metrics[source][key] = value
        evidence[key] = dict(field=key, value=value, source=source)
        return value

    def calc(key, value):
        return add("analytical_roofline", key, value)

    hw = HARDWARE
    static = row.get("static") or {}
    for key in ELF:
        add("static_elf", key, static.get(key))
    for key in ("us", "vs_torch", "wall_iqr", "grid", "threads", "dynamic_lds_bytes"):
        add("measured", key, row.get(key))
    for key in ("kernel_time_us", "l2_read_kb", "l2_write_kb", "l2_hit_pct", "l1_stall_pct",
                "processed_alu_instructions_pct", "lds_bank_conflict_pct", "l1_active_pct", "l2_write_stall_pct",
                "dram_bytes", "dynamic_mmac_pct", "occupancy_pct", "pipeline_stall_pct"):
        add("measured", key, pmc.get(key))
    for direction, field in (("read", "logical_input_bytes"), ("write", "logical_output_bytes")):
        amount = calc(field, work.get(field))
        size = metrics["measured"].get(f"l2_{direction}_kb")
        key = f"l2_{direction}_amplification"
        calc(key, size*1024/amount if size is not None and amount else pmc.get(key))
    for key in ("copy_gb_s", "fp32_tf_s", "fp16_tf_s", "launch_floor_us"):
        add("measured", key, calibration.get(key))
    for key in ("logical_bytes", "flops", "arithmetic", "aligned_vec_eligible", "masked_stride",
                "strided_last_axis", "terms_per_result", "cancellation_possible", "row_pitch_bytes", "output_shape"):
        calc(key, work.get(key))
    us = row["us"]
    threads = row["threads"]
    blocks = calc("grid_blocks", math.prod(row["grid"]))
    outputs = calc("output_elements", work.get("output_elements"))
    units = calc("independent_work_items", work.get("independent_work_items", outputs))
    calc("additional_independent_blocks", max(0, units-blocks) if units else None)
    count = hw["compute_units"]
    reach = calc("cu_reach_pct", min(100., 100.*blocks/count))
    calc("blocks_per_cu", blocks/count)
    slots = math.ceil(blocks/count)*count
    waste = calc("tail_waste_pct", 100.*(slots-blocks)/slots)
    wave = static.get("wavefront_size") or hw["wavefront_size"]
    results = calc("reduction_results", work.get("reduction_results"))
    waves = math.ceil(threads/wave)
    per_result = calc("waves_per_result_estimate", blocks*waves/results if results and blocks <= results else None)
    calc("results_per_block_mean", results/blocks if results and blocks <= results else None)
    lanes = calc("active_lanes_pct", 100.*threads/(waves*wave))
    # A grid may reach all CUs but supply very few waves. Never report this as occupancy.
    issued = calc("grid_waves_per_cu", blocks*waves/count)
    supply = calc("grid_wave_supply_pct", min(100., 100.*issued/hw["max_waves_per_cu"]))
    bound, limiter = _residency(static, threads, row.get("dynamic_lds_bytes"), hw)
    calc("resident_waves_upper_bound", bound)
    # Counterfactual for this exact grid and block. Relax only modeled resource constraints,
    # respecting whole workgroups even when the wave limit is not divisible by block waves.
    cap = min(issued, bound) if bound else None
    full = min(issued, hw["max_waves_per_cu"] // waves * waves)
    known = (bound and static.get("vgpr_count") and static.get("sgpr_count")
             and static.get("group_segment_fixed_size") is not None and row.get("dynamic_lds_bytes") is not None)
    calc("concurrent_waves_per_cu_cap", cap)
    calc("resource_relief_waves_per_cu", full-cap if known else None)
    if known and issued < bound:
        limiter = "grid"
    calc("limiting_resource", limiter)
    volume, flops = work.get("logical_bytes"), work.get("flops")
    bw = calc("logical_gb_s", volume/us/1e3 if volume else None)
    rate = calc("logical_tf_s", flops/us/1e6 if flops is not None else None)
    ai = calc("arithmetic_intensity", flops/volume if volume and flops is not None else None)
    measured = metrics["measured"]
    peak_bw = measured.get("copy_gb_s")
    peak_key = str(work.get("arithmetic")) + "_tf_s"
    peak = measured.get(peak_key)
    floor = measured.get("launch_floor_us")
    ridge = calc("ridge_flop_per_byte", peak*1000/peak_bw if peak and peak_bw else None)
    bp = calc("effective_bw_pct", 100.*bw/peak_bw if bw is not None and peak_bw else None)
    cp = calc("effective_compute_pct", 100.*rate/peak if rate is not None and peak else None)
    # The empirical envelopes need not be hard bounds. Preserve the raw wall and logical rates.
    io_us = calc("logical_transfer_us", volume/(peak_bw*1e3) if volume and peak_bw else None)
    math_us = calc("logical_math_us", flops/(peak*1e6) if flops is not None and peak else None)
    service = calc("roofline_service_us", max(floor, io_us, math_us)
                   if floor and io_us and math_us is not None else None)
    headroom = calc("wall_gap_us", max(0., us-service) if service else None)
    possible = headroom/us if headroom is not None else 1.

    labels = {}
    def flag(tag, gap, *fields):
        item = labels.setdefault(tag, {"tag": tag, "gap": 0., "evidence": []})
        item["gap"] = round(max(item["gap"], gap), 5)
        for k in fields:
            if evidence[k]["value"] is not None and evidence[k] not in item["evidence"]:
                item["evidence"].append(evidence[k])

    concurrency = ("grid_waves_per_cu", "concurrent_waves_per_cu_cap", "resource_relief_waves_per_cu",
                   "resident_waves_upper_bound", "limiting_resource")
    if blocks < count or waste >= THRESHOLDS["tail_waste_pct"]:
        flag("cu_underfilled", max(100-reach, waste)/100, "grid_blocks", "cu_reach_pct", "tail_waste_pct",
             "output_elements", "independent_work_items", "additional_independent_blocks", *concurrency)
    if supply <= THRESHOLDS["resident_pct"]:
        flag("cu_underfilled", 1-supply/100, "grid_wave_supply_pct", "grid_blocks", "threads",
             "output_elements", "independent_work_items", "additional_independent_blocks", *concurrency)
    if bound and 100.*bound/hw["max_waves_per_cu"] <= THRESHOLDS["resident_pct"]:
        for tag in ("cu_underfilled", "resource_pressure"):
            flag(tag, 1-bound/hw["max_waves_per_cu"], *concurrency,
                 "threads", "vgpr_count", "sgpr_count", "group_segment_fixed_size", "dynamic_lds_bytes")
    for k in ("vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size"):
        if (static.get(k) or 0) > 0:
            flag("resource_pressure", 1., k)
    if work.get("aligned_vec_eligible") is False or work.get("masked_stride") is True:
        flag("memory_or_coalescing_bound", .5, "aligned_vec_eligible", "strided_last_axis", "masked_stride")
    for direction, field in (("read", "logical_input_bytes"), ("write", "logical_output_bytes")):
        key = f"l2_{direction}_amplification"
        traffic = metrics["analytical_roofline"].get(key)
        kb = f"l2_{direction}_kb"
        if traffic and traffic >= THRESHOLDS["traffic_multiple"] and kb in measured and work.get(field):
            flag("memory_or_coalescing_bound", 1-1/traffic, kb, field, key)
    if ridge is not None and ai is not None:
        common = ("arithmetic_intensity", "ridge_flop_per_byte", "copy_gb_s", peak_key, "us",
                  "roofline_service_us", "wall_gap_us")
        if ai < ridge and bp is not None and bp < THRESHOLDS["effective_pct"]:
            # A low logical rate at very small volume can be a latency signal. Retain the
            # bandwidth hypothesis, discounting its score by service time relative to launch.
            weight = min(1., io_us/floor) if floor and io_us else 1.
            flag("memory_or_coalescing_bound", weight*min(possible, 1-bp/100), *common,
                 "logical_gb_s", "effective_bw_pct", "logical_transfer_us", "launch_floor_us")
        if ai >= ridge and cp is not None and cp < THRESHOLDS["effective_pct"]:
            flag("compute_or_pipeline_bound", min(possible, 1-cp/100), *common, "logical_tf_s", "effective_compute_pct")
    for k in ("lds_bank_conflict_pct", "l2_write_stall_pct"):
        if (measured.get(k) or 0) >= THRESHOLDS["stall_pct"]:
            flag("memory_or_coalescing_bound", measured[k]/100, k)
    if (measured.get("pipeline_stall_pct") or 0) >= THRESHOLDS["stall_pct"]:
        flag("compute_or_pipeline_bound", measured["pipeline_stall_pct"]/100, "pipeline_stall_pct")
    if (bound and 100.*bound/hw["max_waves_per_cu"] <= THRESHOLDS["resident_pct"]
            and (measured.get("l1_stall_pct") or 0) >= THRESHOLDS["stall_pct"]):
        flag("compute_or_pipeline_bound", measured["l1_stall_pct"]/100, "l1_stall_pct",
             "resident_waves_upper_bound", "vgpr_count", "sgpr_count", "group_segment_fixed_size")
    if floor and us <= floor*THRESHOLDS["launch_multiple"]:
        flag("sync_or_launch_bound", min(1., floor/us), "us", "launch_floor_us")
    if lanes < THRESHOLDS["active_lanes_pct"]:
        flag("sync_or_launch_bound", 1-lanes/100, "threads", "active_lanes_pct")
    # Estimate coordination risk under a uniform partition. No barrier or stall count is inferred.
    if (floor and per_result and per_result > 1 and io_us and math_us is not None
            and max(io_us, math_us) <= floor*THRESHOLDS["short_barrier_multiple"]
            and (static.get("group_segment_fixed_size") or row.get("dynamic_lds_bytes") or 0) > 0):
        flag("sync_or_launch_bound", 1-1/per_result, "waves_per_result_estimate", "reduction_results",
             "terms_per_result", "grid_blocks", "threads", "group_segment_fixed_size", "dynamic_lds_bytes",
             "logical_transfer_us", "logical_math_us", "launch_floor_us")
    if (floor and us <= floor*THRESHOLDS["short_barrier_multiple"] and threads > wave
            and (static.get("s_barrier_count") or 0) > 0):
        flag("sync_or_launch_bound", min(1., floor/us), "threads", "us", "launch_floor_us", "s_barrier_count")
    # Each narrower hypothesis links back to reported fields. These are not verdicts.
    signals = {}
    def signal(key, *fields):
        signals[key] = [evidence[f] for f in fields if evidence[f]["value"] is not None]

    if per_result and per_result > 1:
        signal("cross_wave_risk", "waves_per_result_estimate", "terms_per_result", "threads",
               "group_segment_fixed_size", "s_barrier_count")
    if results and results >= 2*count and blocks == results:
        signal("independent_packing_room", "results_per_block_mean", "grid_blocks", "cu_reach_pct")
    if work.get("cancellation_possible"):
        signal("cancellation_risk", "terms_per_result", "cancellation_possible", "arithmetic")
    if work.get("aligned_vec_eligible") is not None:
        signal("aligned_pitch" if work["aligned_vec_eligible"] else "check_row_or_flat_tail",
               "aligned_vec_eligible", "row_pitch_bytes", "strided_last_axis")
    return {"dims": row["dims"], "metrics": metrics, "signals": signals,
            "labels": sorted(labels.values(), key=lambda item: -item["gap"])}


def attach_profiles(offer, workloads, calibration):
    """Keep per-geometry evidence. A group rank is its largest observed deficit per tag."""
    for group in offer["groups"].values():
        profiles = [bottleneck_profile(row, workloads.get(row["shape"], {}), calibration,
                                       matched_metrics(group, row)) for row in group["details"]]
        gaps = defaultdict(float)
        for profile in profiles:
            for item in profile["labels"]:
                gaps[item["tag"]] = max(gaps[item["tag"]], item["gap"])
        group["bottleneck_profile"] = {"shapes": profiles, "ranked_tags": sorted(gaps, key=gaps.get, reverse=True)}
