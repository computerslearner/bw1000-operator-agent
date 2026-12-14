"""Development-only shape selection. Final qualification remains separate."""
import math


def classify(ratios, iqrs, gates):
    if len(gates) != 2 or len(ratios) != 3 or len(iqrs) != 3:
        return "unconfirmed"
    if any(not math.isfinite(v) or v <= 0 for v in ratios):
        return "unconfirmed"
    if any(not g["stable"] or not math.isfinite(g["min_gain"]) or g["min_gain"] < .03
           for g in gates) or any(not math.isfinite(x) or not 0 <= x <= .1 for x in iqrs):
        return "unstable"
    threshold = 1 + max(g["min_gain"] for g in gates)
    direction = {1 if r >= threshold else -1 if r <= 1/threshold else 0 for r in ratios}
    return {1: "gain", -1: "loss", 0: "flat"}[direction.pop()] if len(direction) == 1 else "unstable"


def assess_windows(runs, target_shapes):
    """The caller binds each pair to the same device, contract and source IDs."""
    shapes = tuple(target_shapes)
    if not shapes or len(set(shapes)) != len(shapes):
        raise ValueError("expected unique target shapes")
    expected = ("control-1", "control-2", "screen", "confirm-1", "confirm-2")
    if tuple(r["label"] for r in runs) != expected:
        raise ValueError("missing or reordered measurements")
    if len({r["report"]["sha256"] for r in runs}) != 5:
        raise ValueError("reused measurement")
    def extract(run, shape):
        item = run["summary"]["shapes"][shape]
        values = [item[k]["relative_iqr"] for k in ("reference", "candidate")]
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("invalid IQR")
        speed = item["speedup"]
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("invalid speedup")
        return speed, max(values)
    gates = []
    for run in runs[:2]:
        measurements = [extract(run, k) for k in shapes]
        d = max(max(s, 1/s)-1 for s, _ in measurements)
        gates.append({"stable": d <= .1 and all(i <= .1 for _, i in measurements),
                      "min_gain": max(.03, 3*d), "noise": d})
    results = {}
    for k in shapes:
        speedups, iqrs = zip(*(extract(run, k) for run in runs[2:]))
        results[k] = {"status": classify(speedups, iqrs, gates),
                      "speedups": list(speedups), "relative_iqrs": list(iqrs)}
    return {"gates": gates, "shapes": results}


def update(pool, candidate, versus_g0, versus_current):
    """Only the development pool changes. A second challenger needs direct evidence."""
    if candidate == pool["g0"]:
        raise ValueError("self comparison")
    best = dict(pool["best"])
    for shape, result in versus_g0["shapes"].items():
        current = best[shape]
        if current == candidate or result["status"] != "gain":
            continue
        if current != pool["g0"]:
            other = versus_current.get(current)
            if not other or other["shapes"].get(shape, {}).get("status") != "gain":
                continue
        best[shape] = candidate
    return {**pool, "best": best}
