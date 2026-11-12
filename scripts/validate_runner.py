"""Real HCU development validation. Timing noise is reported, never hidden."""
import json
import statistics
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner.contract import ROOT
from runner.evaluate import evaluate_candidate


def main():
    runs = []
    for name, block in (("normal_256_a", 256), ("normal_256_b", 256), ("normal_512", 512)):
        report, path = evaluate_candidate("kernels/add_relu_fp32.py", block=block)
        assert report["status"] in ("passed", "timing_unstable"), report
        assert report["correctness"]["status"] == "passed"
        assert len(report["correctness"]["cases"]) == 24
        assert report["compile"]["seconds"] > 0
        assert report["correctness"]["seconds"] > 0
        for shape in report["timing"]["shapes"]:
            for implementation in ("reference", "candidate"):
                samples = shape[implementation]["samples_us"]
                assert len(samples) == 9 and min(samples) > 0
                assert statistics.median(samples) == shape[implementation]["median_us"]
        runs.append({"name": name, "report": str(path), "status": report["status"],
                     "timing": report["timing"]})
        print(name, report["status"], path, flush=True)
    for name, expected in (("missing_tail", "correctness_failed"),
                           ("compile_failure", "compile_failed")):
        report, path = evaluate_candidate(f"tests/fixtures/{name}.py", fixture=True)
        assert report["status"] == expected, report
        assert report["timing"]["status"] == "not_run", report
        assert report["decision"] == "not_ranked_fixture"
        if name == "missing_tail":
            assert sum(r["status"] == "failed" for r in report["correctness"]["cases"]) == 12
        else:
            assert report["compile"]["status"] == "failed"
            assert report["compile"]["seconds"] > 0
        runs.append({"name": name, "report": str(path), "status": report["status"]})
        print(name, report["status"], path, flush=True)
    comparisons = []
    first, second = runs[0]["timing"]["shapes"], runs[1]["timing"]["shapes"]
    for left, right in zip(first, second):
        values = [left["candidate"]["median_us"], right["candidate"]["median_us"]]
        comparisons.append({"N": left["N"], "candidate_medians_us": values,
                            "max_min_ratio": max(values) / min(values)})
    stable = (all(r["status"] == "passed" for r in runs[:3])
              and all(r["max_min_ratio"] <= 1.2 for r in comparisons))
    result = {"validation": "passed", "runs": runs, "repeat_comparison": comparisons,
              "development_timing_stable": stable,
              "repeat_rule": "development flag only: same-plan median ratio <=1.2; per-run IQR <=15%",
              "formal_performance_eligible": False}
    out = ROOT / "reports/runner_validation.json"
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("RUNNER_FUNCTIONAL_VALIDATION_PASSED; timing_stable =", stable, flush=True)


if __name__ == "__main__":
    main()
