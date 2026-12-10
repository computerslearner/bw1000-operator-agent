import csv
import json
import sys
from pathlib import Path
from collections import defaultdict
from statistics import median, quantiles

folder, kind, stage = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
protocol = json.loads((folder / "protocol.json").read_text())

def observations(label):
    base = folder / (kind + "-" + label)
    report = json.loads((base / "report.json").read_text())
    assert report["completed"] > report["started"]
    assert report["device"]["pci_bus_id"] == protocol["pci"]
    records = defaultdict(list)
    with (base / "samples.csv").open() as f:
        for row in csv.DictReader(f):
            records[(row["config"], row["metric"])].append(float(row["us"]))
    rows = {}
    for r in report["results"]:
        k = tuple(r["config"])
        key = "-".join(map(str, k))
        values = records[key, "event_single"]
        wall = records[key, "full_wall_group_mean"]
        assert len(values) == 140 and len(wall) == 7 and all(v > 0 for v in values + wall)
        q = quantiles(values, n=4, method="inclusive")
        assert r["correct"] and median(values) == r["event_us"] and sorted(values)[125] == r["p90_us"]
        assert r["relative_iqr"] == (q[2]-q[0])/median(values)
        assert median(wall) == r["wall_group_median_us"]
        work = k[0]*256*k[1]*k[2]*2 if kind=="fma" else 2*k[0]
        assert r["throughput"] == work / median(values) / (1e6 if kind=="fma" else 1e3)
        rows[k] = r
    assert list(rows) == list(map(tuple, protocol[kind]))
    return rows, report

def stable(x, y):
    return max(x,y) <= 1.05 * min(x,y)

scan, first = observations("scan")
nomination = folder / (kind + "-nomination.json")
if stage == "nominate":
    if kind == "copy":
        axes = [sorted(k for k in scan if k[0] >= 8*protocol["cache_bytes"])]
    else:
        axes = [sorted(k for k in scan if k[1:]==(256,8))]
        axes += [sorted(k for k in scan if k[0]==1280 and k[2]==c) for c in (1,4,8,16)]
    candidates = []
    for axis in axes:
        for a,b in zip(axis,axis[1:]):
            x,y=scan[a],scan[b]
            if max(x["relative_iqr"],y["relative_iqr"]) <= .05 and stable(x["throughput"],y["throughput"]):
                candidates.append((min(x["throughput"],y["throughput"]),a,b))
    selected=max(candidates) if candidates else None
    with nomination.open("x") as f:
        json.dump({"pair":selected[1:] if selected else [],"qualifying_pairs":candidates},f,indent=2)
    print("nomination", kind, selected)
else:
    confirm, second = observations("confirm")
    assert first["pid"] != second["pid"] and first["completed"] < second["started"]
    keys = list(map(tuple,json.loads(nomination.read_text())["pair"]))
    rates = [[table[k]["throughput"] for k in keys] for table in (scan,confirm)]
    valid = bool(keys) and all(stable(*r) for r in rates) and all(stable(*r) for r in zip(*rates)) and all(table[k]["relative_iqr"] <= .05 for table in (scan,confirm) for k in keys)
    result = {"kind":kind,"confirmed":valid,"reference":min(map(min,rates)) if valid else None,
              "unit":"TFLOP/s" if kind=="fma" else "GB/s","configs":keys,"point_medians":rates,
              "pids":[first["pid"],second["pid"]],"event_count":len(scan)*280}
    with (folder/(kind+"-result.json")).open("x") as f:json.dump(result,f,indent=2)
    print(result)
