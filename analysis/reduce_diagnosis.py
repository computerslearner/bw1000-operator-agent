"""ReduceSum diagnostics. Keep HIP event controls and PMC windows separate."""
import json
from pathlib import Path
import re
from statistics import median

from analysis.pmc_fields import bind
from optimization.reduce_probe import COMMAND, SOURCE, summarize
from optimization.reduce_variants import WIDE
from runner.observation import digest

FIELDS = {
    "pmc": {"l2_hit_pct": ("L2 cache hit rate", "(%)"),
            "l1_unit_stalled_pct": ("L1 cache unit is stalled", "(%)")},
    "pmc-read": {"l2_read_vendor_kb": ("size of L2 cache read", "(kilobytes)")},
    "pmc-write": {"l2_write_vendor_kb": ("size of L2 cache write", "(kilobytes)")},
}


def metrics(rows, mode):
    if len(rows) != 20:
        raise ValueError("expected twenty PMC launches")
    result = {}
    for name, (field, unit) in FIELDS[mode].items():
        values = []
        for row in rows:
            raw = row.get(field, "")
            if not re.fullmatch(r"\d+(?:\.\d+)?" + re.escape(unit), raw):
                raise ValueError("unexpected counter format: " + field)
            value = float(raw[:-len(unit)])
            if value > (100 if unit == "(%)" else 10**9):
                raise ValueError("counter outside range")
            values.append(value)
        result[name] = median(values)
    return result


def hypothesis(counters, controls):
    ratios = [row["scalar_sink"]["median_us"]/row["vector_sink"]["median_us"] for row in controls]
    combine = [row["block"]["median_us"]/row["wave"]["median_us"] for row in controls]
    stable = (len(controls) == 2 and all(v["riqr"] <= .10 for row in controls for v in row.values())
              and all(max(row[m]["median_us"] for row in controls) <=
                      1.10*min(row[m]["median_us"] for row in controls) for m in controls[0]))
    # Conservative routing heuristics. These are not hardware saturation thresholds.
    focus = "unknown"
    if stable and counters["l2_hit_pct"] < 10 and min(ratios) >= 1.10:
        focus = "try_vector_load"
    elif stable and min(combine) > 1.10:
        focus = "try_wave"
    elif stable and max(combine) <= 1.03:
        focus = "try_load_overlap"
    return dict(focus=focus, stable_controls=stable, scalar_over_vector=ratios, block_over_wave=combine,
                dram_utilization=None, achieved_occupancy=None, memory_stall=None,
                prompt={"hypothesis":focus, "l2_hit_pct":round(counters["l2_hit_pct"],2),
                        "probe_scalar_over_vector":round(min(ratios),3) if stable else None})


def diagnose(folder, start, image, output):
    controls, evidence = [], {}
    for index in (1,2):
        path = folder / f"controls{index}/controls.json"
        log = path.with_name("process.log")
        item = json.loads(path.read_bytes())
        if (item["device"]["pci_bus_id"] != start["pci"] or item["image"] != image
                or item["source"] != digest(SOURCE) or item["command"] != COMMAND
                or item["log"] != digest(log) or item["samples"] != summarize(log.read_text())):
            raise ValueError("control provenance mismatch")
        controls.append(item["samples"])
        evidence[str(path)] = digest(path)
    data = {}
    for key in ("L02", "L04"):
        m,n = WIDE[key]
        counters = {}
        for mode in FIELDS:
            path = folder / (("" if mode == "pmc" else mode)+str(n)) / "result.json"
            record = json.loads(path.read_bytes())
            if (record["status"] != "process_completed" or record["command"][1] != "--"+mode
                    or record["baseline_sha256"] != start["timed"]["sha256"]
                    or record["package_sha256"] != start["package"]["sha256"]
                    or record["candidate"] != start["candidate"] or record["case"] != f"{m}x{n}"
                    or record["worker"]["device"]["pci_bus_id"] != start["pci"]):
                raise ValueError("wrong counter provenance")
            fields = bind(path, output / f"{key}-{mode}.json")
            counters.update(metrics(fields["raw_dispatch_fields"], mode))
            evidence[str(path)] = digest(path)
        data[key] = dict(counters=counters, **hypothesis(counters,[row[str(n)] for row in controls]))
    return {"shapes":data, "inputs":evidence}
