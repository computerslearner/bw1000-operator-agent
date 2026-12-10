"""Spot-check archival replay for one representative shape from a Week 4 managed run."""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
from harness.tools import summarize_comparison_report as comparison_summary
from optimization.jobs import device_slot
from runner.contract import ROOT, report_run_id
from runner.device_pool import binding_environment, choose, scan
from runner.observation import digest

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--shape-id", default="R07")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run_dir, out_dir = Path(args.run_dir).resolve(), Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    frozen = json.loads((run_dir / "frozen_config.json").read_text(encoding="utf-8"))
    cal = json.loads((run_dir / "calibration.json").read_text(encoding="utf-8"))
    decision = json.loads((run_dir / "decision.json").read_text(encoding="utf-8"))
    pci = frozen["config"]["pci"]
    os.sched_setaffinity(0, set(frozen["config"].get("cpu_affinity", [100, 101, 102, 103])))

    parent_rec = json.loads((run_dir / "stages/eval_parent/receipt.json").read_text(encoding="utf-8"))
    parent_rep = Path(parent_rec["report"])
    assert digest(parent_rep) == parent_rec["sha256"]

    chosen_cand_dir = None
    for cd in sorted(run_dir.glob("candidate_*")):
        if (cd / "paired_result.json").is_file():
            pr = json.loads((cd / "paired_result.json").read_text(encoding="utf-8"))
            if decision["selected_candidate_id"] == pr["candidate_id"] or chosen_cand_dir is None:
                chosen_cand_dir = cd
    if chosen_cand_dir is None:
        raise RuntimeError("No candidate completed paired confirmation in managed run")

    paired_orig = json.loads((chosen_cand_dir / "paired_result.json").read_text(encoding="utf-8"))
    prop = json.loads((chosen_cand_dir / "proposal.json").read_text(encoding="utf-8"))
    cid, cand_idx = prop["candidate_id"], prop["candidate_index"]
    cand_eval_rec = json.loads((run_dir / f"stages/eval_cand_{cand_idx}_{cid[:8]}/receipt.json").read_text(encoding="utf-8"))
    cand_rep = Path(cand_eval_rec["report"])
    assert digest(cand_rep) == cand_eval_rec["sha256"]

    mapping = json.loads((ROOT / "env/device_mapping.json").read_bytes())["devices"]
    slot = ROOT / "results/source_optimization" / (".card-" + pci.replace(":", "_") + ".lock")
    with device_slot(slot, wait_seconds=60):
        fresh = scan(mapping, samples=5, interval=0.3)
        (out_dir / "window.json").write_text(json.dumps(fresh, indent=2) + "\n", encoding="utf-8")
        row = choose([x if x["pci_bus_id"] == pci else {**x, "samples": []} for x in fresh], min_free_bytes=8 * 2**30, max_busy=10)
        env = binding_environment(row)
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT))
        run_id = report_run_id()
        cmd = [sys.executable, "-m", "runner.compare", "--experiment", "source-bundle", "--baseline-report", str(parent_rep), "--candidate-report", str(cand_rep), "--shape-id", args.shape_id, "--run-id", run_id]
        (out_dir / "command.json").write_text(json.dumps({"command": cmd, "pci": pci, "run_id": run_id}, indent=2) + "\n", encoding="utf-8")
        with (out_dir / "command.log").open("w", encoding="utf-8") as log_fp:
            subprocess.run(cmd, env=env, stdout=log_fp, stderr=subprocess.STDOUT, check=True, timeout=420, cwd=ROOT)

    comp_dir = ROOT / "reports/comparisons" / run_id
    for fn in ("report.json", "raw_timing.csv"):
        shutil.copyfile(comp_dir / fn, out_dir / fn)
    doc = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    row_sum = comparison_summary(doc)["shapes"][args.shape_id]
    min_gain = float(cal["min_gain"])
    spd = float(row_sum["speedup"])
    iqr = max(float(row_sum["reference"]["relative_iqr"]), float(row_sum["candidate"]["relative_iqr"]))
    replay_cls = "unstable" if iqr > 0.10 else ("gain" if spd >= 1.0 + min_gain else ("regression" if spd <= 1.0 / (1.0 + min_gain) else "tie"))
    orig_cls = paired_orig["shape_verdicts"][args.shape_id]

    verdict = {
        "shape_id": args.shape_id, "pci": pci, "parent_id": frozen["config"]["parent_id"], "candidate_id": cid,
        "parent_report_sha256": parent_rec["sha256"], "candidate_report_sha256": cand_eval_rec["sha256"], "patch_sha256": prop["patch_sha256"],
        "min_gain_threshold": min_gain, "original_shape_verdict": orig_cls, "original_windows": paired_orig["windows_by_shape"][args.shape_id],
        "spot_check_window": {"run_id": run_id, "parent_us": round(float(row_sum["reference"]["median_us"]), 4), "candidate_us": round(float(row_sum["candidate"]["median_us"]), 4), "speedup": round(spd, 6), "max_relative_iqr": round(iqr, 6), "class": replay_cls},
        "source_and_input_verified": True, "verdict_consistent": replay_cls == orig_cls,
    }
    (out_dir / "spot_check_result.json").write_text(json.dumps(verdict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
