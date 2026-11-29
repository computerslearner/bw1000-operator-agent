"""Parse exact vendor field names; do not infer undocumented counter semantics."""
import argparse
import json
import math
import re
from pathlib import Path

from analysis.device_resources import bound_package
from runner.observation import digest
from runner.process import save

RESOURCES=("vgpr count","sgpr count","shared memory size","scratch size")


def parse_text(text,kernel,calls):
    blocks=re.split(r'^kernel-name:"([^"]+)"\s*$',text,flags=re.MULTILINE)
    rows=[]
    for i in range(1,len(blocks),2):
        name=blocks[i]
        if name!=kernel:raise ValueError("PMC contains another kernel")
        fields={}
        for line in blocks[i+1].splitlines():
            match=re.fullmatch(r"\s+(.+?)\s{2,}(\S.*)",line)
            if match:fields[match[1].strip()]=match[2].strip()
        rows.append(fields)
    if len(rows)!=calls:raise ValueError("PMC dispatch count differs from the isolated worker")
    try:
        indices=[int(r["kernel dispatch index"]) for r in rows]
        resources={key:[int(row[key]) for row in rows] for key in RESOURCES}
    except (KeyError,ValueError):raise ValueError("PMC resource fields are incomplete") from None
    if len(set(indices))!=calls or set(indices)!=set(range(calls)):
        raise ValueError("PMC dispatch indices are incomplete or repeated")
    if any(v<0 for values in resources.values() for v in values):raise ValueError("negative PMC resource count")
    return {"evidence_level":"hardware_profile","kernel":kernel,"dispatches":calls,"raw_dispatch_fields":rows,
        "reported_resources":{key:values[0] if len(set(values))==1 else values for key,values in resources.items()},
        "units":{"vgpr count":"vendor-reported register count","sgpr count":"vendor-reported register count",
                 "shared memory size":"vendor size field; byte interpretation not assumed",
                 "scratch size":"vendor size field; byte interpretation not assumed"},
        "unknown":["occupancy","private_register_liveness","memory_bandwidth","percentage_denominators"],
        "meaning":"exact per-dispatch vendor resource fields; no lifetime or normal-performance inference"}


def bind(result_path,output):
    raw=json.loads(result_path.read_bytes())
    worker=raw.get("worker")
    if worker is None:raise ValueError("PMC worker completion was not verified")
    baseline_path=Path(raw["baseline_report"])
    if digest(baseline_path)!=raw["baseline_sha256"]:raise ValueError("PMC baseline changed")
    baseline=json.loads(baseline_path.read_bytes())
    candidate,package_path,package=bound_package(baseline)
    if (candidate.id!=raw["candidate"] or digest(package_path)!=raw["package_sha256"]
            or worker["candidate_package_sha256"]!=raw["package_sha256"]
            or worker["device"]["pci_bus_id"]!=baseline["device"]["pci_bus_id"]):
        raise ValueError("PMC source or device binding mismatch")
    artifact=next((r for r in raw["artifacts"] if r["file"].endswith(".txt")),None)
    if artifact is None:raise ValueError("no standalone PMC text")
    text_path=result_path.parent/artifact["file"]
    if digest(text_path)!=artifact["sha256"]:raise ValueError("PMC text changed")
    value=parse_text(text_path.read_text(),raw["kernel"],raw["calls"])
    graph=package["cases"][raw["case"]]["graph"]
    if len(graph["calls"])!=1:raise ValueError("PMC package has an ambiguous launch sequence")
    call=graph["calls"][0]
    expected_group=math.prod(call["block"])
    expected_items=expected_group*math.prod(call["grid"])
    value.update(candidate=candidate.id,source_manifest_sha256=candidate.manifest_sha256,
                 package_sha256=raw["package_sha256"],case=raw["case"],device_pci_bus_id=worker["device"]["pci_bus_id"],
                 probe_sha256=digest(result_path),raw_text_sha256=digest(text_path),
                 workgroup_matches=all(int(r["work group size"])==expected_group for r in value["raw_dispatch_fields"]),
                 reported_grid_matches_total_workitems=all(int(r["grid size"])==expected_items for r in value["raw_dispatch_fields"]),
                 logical_grid_blocks=math.prod(call["grid"]),threads_per_block=expected_group,normal_benchmark=False)
    if not value["workgroup_matches"] or not value["reported_grid_matches_total_workitems"]:
        raise ValueError("PMC launch fields do not match the bound package")
    save(output,value)
    return value


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("result",type=Path);cli.add_argument("output",type=Path)
    args=cli.parse_args()
    data=bind(args.result,args.output)
    print(json.dumps({k:v for k,v in data.items() if k!="raw_dispatch_fields"},ensure_ascii=False))
