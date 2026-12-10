"""Compare verified same-input hipprof captures for a source campaign's focus."""
import argparse
import json
from pathlib import Path
from statistics import median

from agent.source_workflow import load_profile_context
from runner.observation import digest


def kernel_sum_median(analysis):
    """Aggregate ordered kernel samples from one instrumented call at a time."""
    samples = analysis["kernel_timing"]["samples_us"]
    width = len(analysis["observed_launch_sequence"])
    if width < 1 or len(samples) != analysis["profiled_calls"] * width:
        raise ValueError("incomplete per-call trace samples")
    return median(sum(samples[i:i + width]) for i in range(0, len(samples), width))


def profile_record(directory):
    directory = Path(directory).resolve()
    task, _, report, _, parent, _ = load_profile_context(directory)
    meta = json.loads((directory / "metadata.json").read_bytes())
    path = directory / "analysis.json"
    analysis = json.loads(path.read_bytes())
    worker = meta["worker"]
    identity = {
        "task": task.key, "contract": report["task_hash"],
        "shape_id": analysis["shape_id"], "shape": analysis["shape"],
        "input_sha256": analysis["input_sha256"], "pci": analysis["device_pci_bus_id"],
        "environment": report["environment_id"], "runtime": worker["runtime"],
        "launcher": meta.get("launch_binding"), "backend": meta.get("execution_backend"),
        "image": meta.get("scoring_image"), "profile_source": analysis["profile_source_sha256"],
        "analysis_source": analysis["analysis_source_sha256"], "calls": analysis["profiled_calls"],
        "counter_probe": bool(meta.get("counter_probe")),
    }
    if report.get("engineering_context") is not None:
        identity["engineering_context"] = report["engineering_context"]
    return identity, {
        "candidate": parent.id, "trace_sha256": analysis["trace_sha256"],
        "analysis_sha256": digest(path), "kernel_count_per_call": len(analysis["observed_launch_sequence"]),
        "median_kernel_sum_us": kernel_sum_median(analysis),
        "launches": analysis["launch_configurations"],
    }


def compare(published, candidate):
    left, reference = profile_record(published)
    right, trial = profile_record(candidate)
    differences = [key for key in sorted(left.keys() | right.keys()) if left.get(key) != right.get(key)]
    if differences:
        raise ValueError("incompatible Profile captures: " + ", ".join(differences))
    return {"identity": left, "published": reference, "candidate": trial,
            "scope": "Instrumented kernel activity. Confirm overall gains by pairing complete calls."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("published", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.published, args.candidate), ensure_ascii=False, indent=2))
