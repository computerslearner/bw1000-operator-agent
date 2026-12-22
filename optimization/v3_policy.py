"""Deterministic schedules and arm-local adaptive proposals."""

import math

from optimization.v3_space import MEANING, OPS, ROWS, family, geometry, options

ORDER = {
    "layernorm": ["centered_128", "centered_64", "centered_256", "reread_128"],
    "reduce_sum": ["tiled_128_256", "tiled_64_256", "row_256"],
    "matmul": ["mmac_64_128_32", "mmac_128_64_32", "mmac_64_64_32"],
}


def first_menu(task, sid, start):
    plans = options(task, sid)
    matrix = any(family(p) == "mmac" for p in plans)
    return {
        p: MEANING[family(p)] for p in plans if p != start[0] and not (matrix and family(p) == "scalar")
    }


def strong_first(task, sid, start):
    """Geometry-only baseline. Never use historical shape IDs or runtime feedback."""
    candidates = first_menu(task, sid, start)
    return geometry_first(task, sid, candidates)


def geometry_first(task, sid, candidates=None):
    """Choose one deterministic initial plan from geometry alone."""
    if candidates is None:
        candidates = options(task, sid)
    candidates = list(candidates)
    if not candidates:
        return None
    dims = ROWS[task][sid]["values"]
    op = OPS[task]

    def rank(p):
        g = geometry(task, sid, p)
        f = family(p)
        if f in ("mmac", "halfmm"):
            bm, bn, bk = g["tile"]
            return (
                f != "halfmm",
                bk != 32,
                bm * bn,
                math.ceil(dims[0] / bm) * bm * math.ceil(dims[1] / bn) * bn,
            )
        if f == "linear":
            target = 1024 if math.prod(dims) >= 1048576 else 256
            return (abs(g["tile"] - target), abs(g["threads"] - target // (4 if target == 1024 else 2)))
        if op == "reduce_sum":
            prefer = "grouped" if dims[0] >= 1024 and dims[1] <= 1536 else "tiled"
            return (f != prefer, f != "tiled", abs(g["threads"] - 64), g["tile"])
        return (f != family(start[0]), abs(g["threads"] - 64))

    return min(candidates, key=rank)


def selected(start, history):
    for step in reversed(history):
        if step["result"]["outcome"] == "confirmed":
            return step["trial"]
    return start


def offered(task, sid, start, history, arm, cu):
    """Only the incumbent and this arm's attempts can affect eligibility."""
    parent = selected(start, history)[0]
    used = {start[0]} | {x["trial"][0] for x in history if x["trial"]}
    available = [p for p in options(task, sid) if p not in used]
    if arm == "fixed":
        order = ORDER[OPS[task]] + available
        return "fixed", {p: "fixed" for p in [next((x for x in order if x in available), None)] if p}
    same = [p for p in available if family(p) == family(parent)]
    if history and arm == "strict":
        state, available = "locked", same
    elif history and history[-1]["result"]["outcome"] == "confirmed" and same:
        state, available = "inherit", same
    else:
        state = "reopen" if history else "explore"
    layout = geometry(task, sid, parent)
    scarce = math.prod(layout["grid"]) < cu
    width = ROWS[task][sid]["values"][-1]
    offered = {}
    for p in available:
        f = family(p)
        g = geometry(task, sid, p)
        # Offer alternative mappings, not a cartesian product of thread/tile knobs.
        if f == "mmac":
            m, n, k = g["tile"]
            mode = "shorter K" if k == 16 else "split M" if m < n else "split N" if n < m else "square"
            rank = (max(0, cu - math.prod(g["grid"])), -m * n)
        elif f == "linear":
            mode = "larger tile" if g["tile"] > layout["tile"] else "smaller or equal tile"
            rank = (abs(g["threads"] - (64 if scarce else 256)), -g["tile"])
        else:
            mode = f
            rank = (abs(g["threads"] - (64 if width <= 4096 else 256)),)
        key = (f, mode)
        if key not in offered or rank < offered[key][0]:
            offered[key] = (rank, p)
    return state, {p: MEANING[f] + " / " + mode for (f, mode), (_, p) in offered.items()}


def diagnose(parent, report, calibration, history, cu, state):
    layout = report["layout"]
    return dict(
        parent=parent,
        state=state,
        layout=layout,
        blocks_per_cu=math.prod(layout["grid"]) / cu,
        mmac_in_hip=report["mmac"],
        kernel_declarations=report["global_kernels"],
        initial_torch_and_g0_wall_us=calibration["times"],
        initial_g0_event_speedup=calibration["event"],
        history=[
            dict(
                parent=x["parent"][0],
                attempt=x["trial"][0] if x["trial"] else None,
                outcome=x["result"]["outcome"],
                wall_ratio=x["result"].get("median"),
                gate=x["result"].get("gate"),
            )
            for x in history
        ],
    )
