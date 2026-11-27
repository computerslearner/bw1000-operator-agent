"""Source-bound observations; instrumented activity is never normal timing."""
import copy
import math
import statistics


def normal_summary(report):
    rows = report.get("timing", {}).get("shapes", [])
    result = {}
    for row in rows:
        summary = row["candidate"]["wall_group_mean_us"]
        values = summary["samples_us"]
        if len(values) != 15 or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("normal wall timing requires 15 positive group means per shape")
        median = statistics.median(values)
        q = statistics.quantiles(values, n=4, method="inclusive")
        result[row["shape_id"]] = {"shape": row.get("shape") or [row[axis] for axis in ("M", "N", "K") if axis in row], "median_us": median,
            "p90_us": sorted(values)[math.ceil(.9*len(values))-1], "relative_iqr": (q[2]-q[0])/median,
            "scope": "normal_call_including_output_allocation", "samples": len(values)}
    return result


def profile_facts(analysis, report, source_report, source_sha256):
    if (analysis.get("status") != "analyzed" or analysis.get("normal_benchmark") is not False
            or analysis.get("implementation") != "candidate"
            or analysis.get("source_hash") != report["source_hash"]):
        raise ValueError("a matching candidate-only instrumented analysis is required")
    bundle_keys = ("source_candidate_id", "source_manifest_sha256")
    if any(analysis.get(key) != report.get(key) for key in bundle_keys):
        raise ValueError("profile belongs to a different source bundle")
    identity = {key: report.get(key) for key in ("task_key", "task_hash", "candidate_id", "environment_id")}
    identity["device_pci_bus_id"] = report["device"]["pci_bus_id"]
    for key, value in identity.items():
        if (key in analysis or report.get("source_candidate_id")) and analysis.get(key) != value:
            raise ValueError(f"profile differs in {key}")
    case = report["inputs"]["cases"].get(analysis["shape_id"] + "-uniform-s2026")
    if case is None:
        raise ValueError("profile shape was absent from the evaluation")
    dimensions = [case[axis] for axis in ("M", "N", "K") if axis in case]
    if dimensions and dimensions != analysis["shape"]:
        raise ValueError("profile belongs to different shape dimensions")
    if analysis.get("input_sha256") != case["input_sha256"]:
        raise ValueError("profile belongs to different input values")
    facts = []

    def add(name, value, unit, scope, original, missing=None):
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError("nonfinite or negative profile observation")
        facts.append({"id": report["candidate_id"]+":"+analysis["shape_id"]+":"+name, "name": name, "value": value,
            "unit": unit, "scope": scope, "original_field": original,
            "source_report": str(source_report), "source_sha256": source_sha256,
            "is_estimate": False, "missing_reason": missing if value is None else None})

    add("kernel_median_us", analysis["kernel_timing"]["median_us"], "us", "instrumented_kernel", "kernel_timing.median_us")
    add("kernel_calls", analysis["kernel_calls"], "calls", "instrumented_trace", "kernel_calls")
    add("profiled_calls", analysis["profiled_calls"], "calls", "instrumented_trace", "profiled_calls")
    add("inter_kernel_gap_us", analysis["inter_kernel_gap_us"], "us", "instrumented_trace", "inter_kernel_gap_us")
    for stage in analysis.get("observed_launch_sequence", []):
        position = stage["position"]
        add(f"launch_position{position}.median_us", stage["timing"]["median_us"], "us",
            "instrumented_kernel_position", f"observed_launch_sequence[{position}].timing.median_us")
    for i, launch in enumerate(analysis.get("launch_configurations", [])):
        for field, unit in (("total_blocks", "blocks"), ("threads_per_block", "threads"), ("dynamic_shared_bytes", "bytes")):
            add(f"launch{i}.{field}", launch.get(field), unit, "launch_configuration",
                f"launch_configurations[{i}].{field}", "not present in launch arguments")
    for field, unit in (("occupancy", "ratio"), ("memory_bandwidth", "bytes/s"),
                        ("compute_utilization", "ratio"), ("stall_ratio", "ratio"), ("vgpr_per_thread", "registers")):
        add(field, None, unit, "hardware_counter", field,
            "API/activity collection does not provide this hardware counter")
    return {"schema_version": "profile-feedback-v1", "candidate_id": report["candidate_id"],
        "source_hash": report["source_hash"], "task_hash": report["task_hash"],
        "environment_id": report["environment_id"], "device": report["device"],
        "shape_id": analysis["shape_id"], "shape": analysis["shape"],
        "input_sha256": analysis["input_sha256"], "observations": facts,
        "missing": [{"name": f["name"], "reason": f["missing_reason"]} for f in facts if f["value"] is None],
        "limits": analysis.get("limits", []),
        **{key: report[key] for key in bundle_keys if key in report}}


def diagnose(structured):
    """Heuristic signals, not platform-calibrated bottleneck classifications."""
    signals = []
    for fact in structured.get("observations", []):
        if fact["name"].endswith(".total_blocks") and fact["value"] is not None and fact["value"] <= 4:
            signals.append({"signal": "small_grid", "evidence": [fact["id"]],
                "hypothesis": "insufficient exposed parallelism is possible; test an alternative mapping",
                "is_platform_fact": False})
    if structured.get("missing"):
        signals.append({"signal": "hardware_counters_missing", "evidence": [],
                        "hypothesis": "cannot classify compute/memory/synchronization from activity alone"})
    return {"bottleneck": "unknown", "signals": signals}


def feedback_view(history, mode):
    if mode not in ("F0", "F1", "F2", "F3"):
        raise ValueError("unknown feedback mode")
    rows = []
    for row in history:
        item = {key: row.get(key) for key in ("candidate_id", "status", "correct", "compile_status")}
        if row.get("failure"):
            item["failure"] = copy.deepcopy(row["failure"])
        if mode != "F0":
            item["timing"] = copy.deepcopy(row.get("timing", {}))
            if "timing_eligible" in row:
                item["timing_eligible"] = row["timing_eligible"]
                item["timing_warning"] = row["timing_warning"]
        if mode in ("F2", "F3"):
            item["profiles"] = [copy.deepcopy(p["raw" if mode == "F2" else "structured"])
                                for p in row.get("profiles", [])]
        rows.append(item)
    return rows
