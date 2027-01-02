"""Physical choices for the HW arm. No timing predictions, task lookup or promotion rules."""
from itertools import product
from functools import lru_cache
import math

from agent.hip_forge_bottleneck import HARDWARE, action_menu, tile_costs


def more(candidate, before):
    return all(a >= b for a, b in zip(candidate, before, strict=True)) and candidate != before


TILE_AXES = ("bm", "bn", "wm", "wn")


def check_tile(knobs):
    """Run the emitter's pure constraints. No source construction or performance sorting."""
    from optimization.hip_gfx936_library import check_kmajor_tile, check_lds_tile
    args = [knobs[k] for k in ("bm", "bn", "bk", "wm", "wn")]
    pipe = knobs["pipeline"]
    if pipe.startswith("kmajor_"):
        precision = "f16_mmac" if "_f16_" in pipe else "f32_mmac"
        kind = "reg_prefetch" if pipe.endswith("_prefetch") else "reg_double_buffer"
        return check_kmajor_tile(*args, precision, kind, "plain", 1)
    return check_lds_tile(*args, knobs["precision"], pipe, knobs["pad_a"], knobs["pad_b"], knobs["b_layout"])


@lru_cache(maxsize=1024)
def _tile_completions(key, fields):
    fixed = dict(zip(TILE_AXES, map(int,key.split("/")), strict=True))
    legal = []
    for values in product(*(domain for _,domain in fields)):
        pick = dict(zip((k for k,_ in fields),values,strict=True))
        try:
            check_tile({**fixed,**pick})
        except ValueError:
            continue
        legal.append(pick)
    return tuple(legal)


def tile_domain(keys, domains, rejected=None):
    """Project legal completions onto named fields. Never decode a model choice into another one."""
    fields = tuple((k,tuple(domains[k])) for k in
                   ("pipeline","bk","precision","b_layout","pad_a","pad_b") if k in domains)
    allowed = {k:set() for k,_ in fields}
    layout, depths, repairs = {}, {}, {}
    if rejected:
        previous = {k:rejected[k] for k,_ in fields}
        previous["launch_tuple"] = "/".join(str(rejected[k]) for k in TILE_AXES)
    for key in keys:
        values = _tile_completions(key,fields)
        if not values:
            continue
        depths[key] = sorted({v["bk"] for v in values})
        for v in values:
            for k,val in v.items():
                allowed[k].add(val)
            if "b_layout" in v:
                pads = layout.setdefault(v["precision"],{}).setdefault(v["b_layout"],{"pad_a":set(),"pad_b":set()})
                for k in pads:
                    pads[k].add(v[k])
            if rejected:
                diff = [(k,val) for k,val in dict(v,launch_tuple=key).items() if previous[k]!=val]
                if len(diff)==1:
                    repairs.setdefault(diff[0][0],set()).add(diff[0][1])
    for choices in layout.values():
        for pads in choices.values():
            for k in pads:
                pads[k] = sorted(pads[k])
    return dict(launch_tuple=list(depths),depths=depths,layout=layout,
                fields={k:[x for x in values if x in allowed[k]] for k,values in fields},
                one_field_repairs={k:sorted(v) for k,v in repairs.items()})


def conditional_tiles(spec):
    """Union of exact rectangular subsets, with ordinary named fields in every reply.

    Merge rows along one axis only if every other axis is identical. Grouping
    does not fill holes in the legal set or resolve a proposal for the model.
    """
    from agent.hip_forge_roles import schema
    props = spec["properties"]
    fields = tuple((k,tuple(props[k]["enum"])) for k in
                   ("pipeline","bk","precision","b_layout","pad_a","pad_b") if k in props)
    keys = props["launch_tuple"]["enum"]
    axes = ["launch_tuple",*(k for k,_ in fields)]
    boxes = [((key,),*((v[name],) for name,_ in fields))
             for key in keys for v in _tile_completions(key,fields)]
    if not boxes:
        raise ValueError("empty tile grammar")
    for i in [0,*range(len(axes)-1,0,-1)]:
        groups = {}
        for row in boxes:
            groups.setdefault(row[:i]+row[i+1:],[]).extend(row[i])
        boxes = [rest[:i]+(tuple(values),)+rest[i:] for rest,values in groups.items()]
    branches = []
    for row in boxes:
        sub = dict(props)
        for name,values in zip(axes,row,strict=True):
            sub[name] = dict(props[name],enum=list(values))
        # Determine the geometry before narrowing bank layout or depth.
        order = ["ticket","action","launch_tuple","bk"]
        branches.append(schema({k:sub[k] for k in dict.fromkeys(order+list(sub))}))
    return {"anyOf":branches}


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
