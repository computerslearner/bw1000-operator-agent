"""Strict F0-F3 visibility, with raw/structured views of exactly one trace."""
import statistics


def normalize_profile(raw):
    events=raw.get("traceEvents",[])
    devices={str(e["pid"]) for e in events if e.get("ph")=="M" and "Compute on Device" in e.get("args",{}).get("name","")}
    rows=[]
    for e in events:
        args=e.get("args",{})
        if e.get("ph")!="X" or str(e.get("pid")) not in devices or "BeginNs" not in args:continue
        begin,end=int(args["BeginNs"]),int(args["EndNs"])
        if end<begin:raise ValueError("invalid profile interval")
        rows.append({"kernel":e.get("name"),"begin_ns":begin,"end_ns":end,"duration_us":(end-begin)/1000,"launch_arguments":args.get("args"),"stream":e.get("tid")})
    spans=sorted((r["begin_ns"],r["end_ns"]) for r in rows);merged=[]
    for begin,end in spans:
        if merged and begin<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],end)
        else:merged.append([begin,end])
    union=sum(b-a for a,b in merged)/1000
    span=(max(b for a,b in spans)-min(a for a,b in spans))/1000 if spans else 0
    return {"kernel_calls":len(rows),"kernel_duration_sum_us":sum(r["duration_us"] for r in rows),
            "kernel_median_us":statistics.median([r["duration_us"] for r in rows]) if rows else None,
            "compute_interval_union_us":union,"first_to_last_compute_span_us":span,"inter_kernel_gaps_us":span-union,
            "kernels":rows,"hardware_dram_bytes":None,"occupancy":None,
            "limits":["instrumented activity, not normal-call timing","gaps cannot be called memory stalls","no hardware counter interpretation"]}


def feedback(mode,observation,profile=None):
    if mode not in ("F0","F1","F2","F3"):raise ValueError("unknown feedback channel")
    visible={"candidate_id":observation["candidate_id"],"compile":observation["compile"],"correctness":observation["correctness"],"evidence_id":observation["report_sha256"]}
    if mode!="F0":
        visible["normal_timing"]={"shape_median_us":observation.get("latencies_us",{}),"qualified_window":observation.get("qualified",False),"scope":"complete normal call, allocations/conversions/dispatch/all launches; terminal group synchronize included"}
    if mode in ("F2","F3"):
        if profile is None:raise ValueError("profile-enabled feedback needs the bound raw observation")
        common={"source_sha256":profile["sha256"],"acquisition":profile["acquisition"]}
        visible["profile"]={**common,"raw":profile["raw"]} if mode=="F2" else {**common,"structured":normalize_profile(profile["raw"])}
    return visible
