"""Physical choices for the HW arm. No timing predictions, task lookup or promotion rules."""
from itertools import product
import math

from agent.hip_forge_bottleneck import HARDWARE, action_menu, tile_costs


def more(candidate, before):
    return all(a >= b for a, b in zip(candidate, before, strict=True)) and candidate != before


def tile_options(group, domains):
    """Correlate tile and wave grid using the existing 16x16 fragment geometry.

    Only the output grid and block are estimated here. Padding, precision and
    staging still need materialization and the ordinary resource checks.
    """
    outputs = [s["metrics"]["analytical_roofline"].get("output_shape")
               for s in group["bottleneck_profile"]["shapes"]]
    costs = tile_costs(outputs, domains)
    if not costs:
        return {}
    order = ["bm", "bn", "wm", "wn"]
    table, useful = {}, {}
    for h, w, y, x in product(*(domains[k] for k in order)):
        threads = y*x*HARDWARE["wavefront_size"]
        if h % (y*16) or w % (x*16) or threads > HARDWARE["max_threads_per_block"]:
            continue
        table[f"{h}/{w}/{y}/{x}"] = [threads, costs["grid_blocks"][f"{h}/{w}"]]
        useful[f"{h}/{w}"] = round(min(
            100*m*n/(blocks*h*w) for (m,n),blocks in zip(outputs, costs["grid_blocks"][f"{h}/{w}"], strict=True)), 2)
    return dict(launch_order=order, launch_tuple=list(table), source_syntax={},
                analytical_roofline={"by_tuple":table, "columns":["block_threads","grid_blocks_in_shape_order"],
                                     "min_useful_output_pct": useful,
                                     "basis":"2D output tiling before padding, staging and LDS checks"})


def layout_pairs(options, domains, probe, rejected):
    """Factor the joint menu into two small tables. Only legal pairs enter the grammar.

    Probe the installed factory, without compiling or scoring. Group swizzling
    permutes block order only, so stays an independent model choice.
    """
    fields = [k for k in ("bk", "precision", "b_layout", "pad_a", "pad_b", "kk_dbuf") if k in domains]
    fixed = {k: values[0] for k, values in domains.items() if k not in fields}
    layouts, tiles, sets, pairs = [], [], [], []
    bounds = {}
    for key in options["launch_tuple"]:
        shape = dict(zip(options["launch_order"], map(int, key.split("/")), strict=True))
        legal, sizes = [], []
        for values in product(*(domains[k] for k in fields)):
            layout = dict(zip(fields, values, strict=True))
            joint = {**shape, **layout}
            if any(all(row.get(k) == v for k,v in joint.items()) for row in rejected):
                continue
            try:
                size = probe({**fixed, **joint})
            except (ValueError, OverflowError):
                continue
            if values not in layouts:
                layouts.append(values)
            legal.append(layouts.index(values))
            sizes.append(size)
        if not legal:
            continue
        if legal not in sets:
            sets.append(legal)
        pairs.extend(f"{len(tiles)}/{i}" for i in legal)
        tiles.append([key, sets.index(legal)])
        footprint = key.rsplit("/",2)[0]
        low, high = bounds.get(footprint, (min(sizes), max(sizes)))
        bounds[footprint] = [min(low, min(sizes)), max(high, max(sizes))]
    options["analytical_roofline"].update(
        layout_order=fields, layouts=[list(row) for row in layouts], tiles=tiles, layout_sets=sets,
        lds_range_bytes=bounds, basis="Factory-legal layouts. Estimated LDS range and useful output by bm/bn.")
    options["launch_tuple"] = [key for key,_ in tiles]
    options["layout_pairs"] = pairs
    return pairs


def packing_costs(options, domains):
    """Compare independent packing with remaining grid reach, never measured occupancy."""
    if "rows_per_block" not in domains:
        return {}
    fixed = {k: v[0] for k, v in domains.items() if len(v) == 1}
    rows = {}
    for key in options["launch_tuple"]:
        args = {**fixed, **dict(zip(options["launch_order"], map(int,key.split("/")),strict=True))}
        _, grid = options["analytical_roofline"]["by_tuple"][key]
        count = HARDWARE["compute_units"]
        rows[str(args["rows_per_block"])] = [
            min(grid), round(100*min(1,min(grid)/count),1),
            round(100*max(1-b/(math.ceil(b/count)*count) for b in grid),1)]
    return dict(by_rows_per_block=rows, packing_columns=["min_blocks","min_cu_reach_pct","max_tail_waste_pct"])


def select_keys(group, options, domains, strategy):
    """A directional experiment uses one configuration across every member.

    For a first sweep, prefer packet loads and avoid sacrificing reachable CUs
    to pack more rows. Retain an exploration path for serial chains on long rows.
    """
    wave, units = HARDWARE["wavefront_size"], HARDWARE["compute_units"]
    before = [math.prod(r["grid"]) for r in group["details"]]
    terms = [s["metrics"]["analytical_roofline"].get("terms_per_result")
             for s in group["bottleneck_profile"]["shapes"]]
    fixed = {k:v[0] for k,v in domains.items() if len(v)==1}
    choices = {}
    for key in options["launch_tuple"]:
        params = {**fixed, **dict(zip(options["launch_order"], map(int,key.split("/")), strict=True))}
        threads, grid = options["analytical_roofline"]["by_tuple"][key]
        width = params.get("vec_width",1)
        row = params.get("threads_per_row")
        packed = params.get("rows_per_block",1)
        if width > 1 and not options["source_syntax"].get(key,{}).get("wide_types"):
            continue
        if strategy == "more_blocks" and not more(grid,before):
            continue
        if strategy == "pack_short_work" and packed <= 1:
            continue
        if strategy == "localize" and (not row or row > wave):
            continue
        if packed > 1 and any(a < min(b,units) for a,b in zip(grid,before,strict=True)):
            continue
        if row and row > wave and terms and all(terms) and max(terms) <= wave*width:
            continue
        if "bm" in params:
            area = params["bm"]*params["bn"]
            if area/threads > HARDWARE["vgpr_max"]:
                continue
        choices[key] = (width,row,packed)
    if strategy == "coalesce" and ("vec_width" in domains or "vec_width" in options["launch_order"]):
        choices = {k:v for k,v in choices.items() if v[0]>1}
    if not group.get("visits") or group.get("unblocks"):
        wide = {k:v for k,v in choices.items() if v[0]>1}
        local = {k:v for k,v in (wide or choices).items() if v[1] and v[1]<=wave}
        if strategy in ("overlap","arithmetic") and not group.get("unblocks"):
            return list(wide or choices)
        choices = local or wide or choices
    return list(choices)


def menu(group, previews):
    """Joint grammar. A fixed edit cannot increase the launch grid or pack new outputs."""
    tags = group["bottleneck_profile"]["ranked_tags"]
    actions = action_menu(tags) or {"unknown":{"inspect":""}}
    entries = []
    for mechanism in group["mechanisms"]:
        options, domains = previews.get(mechanism, ({},{}))
        for tag, hypotheses in actions.items():
            for strategy in hypotheses:
                if mechanism.startswith("slot_patch/") and strategy in (
                        "more_blocks","pack_short_work","partition_work","shrink_lds","localize"):
                    continue
                if mechanism.startswith("catalog/"):
                    if not options and strategy in ("more_blocks","pack_short_work","localize"):
                        continue
                    if options and not select_keys(group,options,domains,strategy):
                        continue
                    if strategy == "overlap" and "pipeline" in domains and domains["pipeline"] == ["sync"]:
                        continue
                entries.append(f"{tag}/{strategy}|{mechanism}")
                if mechanism.startswith("split/"):
                    break
            if mechanism.startswith("split/"):
                break
    work = [s["metrics"]["analytical_roofline"] for s in group["bottleneck_profile"]["shapes"]]
    if any(w.get("cancellation_possible") for w in work):
        # Only compare advertised arithmetic capabilities within the available domain.
        compensated = {m for m,(_,d) in previews.items()
                       if any("compensat" in v or "split" in v for v in d.get("accum_mode",[]))}
        safer = [v for v in entries if v.split("|")[1] in compensated]
        if safer and (not group.get("visits") or "change_arithmetic" in group.get("events",[])):
            entries = [v for v in entries if v in safer or "|catalog/" not in v]
    alternate = [v for v in entries if v.split("|")[0].split("/")[1] != group.get("avoid_strategy")]
    return alternate or entries
