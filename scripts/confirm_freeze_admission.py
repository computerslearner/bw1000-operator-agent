"""Run fresh full-set comparisons only after the pinned admission screen passes."""
from pathlib import Path

from optimization.hip_live_runner import LiveBW1000EvaluatorBackend
from scripts.confirm_qwen_stability import verify_windows
from scripts.qwen_portfolios import ARMS, task_list
from scripts.read_qwen_measurements import checked_report
from scripts.run_qwen_stability import CPU, ROOT, SPEC, check_scan, decisions, engine_for, read, require, save
from scripts.stage_freeze_admission import SCOPES, adjudicate


def confirm(known, out):
    tasks = task_list()
    established = {task: read(known/task/"result.json") for task in tasks}
    verdict = adjudicate(established)
    require(verdict == read(known/"result.json") and verdict["full_known_confirmation_ready"],
            "known screening or pilot calibration incomplete")
    out.mkdir()
    issues, gains = [], []
    for task in tasks:
        target = out/task
        target.mkdir()
        engine, _ = engine_for(task, target)
        for scope, spec in SCOPES.items():
            evaluator = engine.evaluator if spec == SPEC else LiveBW1000EvaluatorBackend(
                task_key=task, selected_card=engine.selected_card, env=engine.bound_env,
                shape_spec=spec, cpu_affinity=[CPU])
            reports = {}
            for arm in ARMS:
                receipt = known/task/scope/arm/"eval_receipt.json"
                report, raw = checked_report(receipt)
                metric = established[task]["measurements"][scope][arm]["metrics"]
                require(report["source_candidate_id"] == metric["id"]
                        and read(receipt)["report_sha256"] == metric["report_sha256"], "replay binding drift")
                evaluator._eval_report_paths[metric["id"]] = raw
                reports[arm] = metric
            ids = sorted(reports["candidate"]["shapes"])
            require(set(reports["pilot"]["shapes"]) == set(ids), "different shapes across arms")
            a, b = (reports[arm]["id"] for arm in ARMS)
            folder = target/scope
            windows = evaluator.compare_five_windows(a, b, ids, folder/"pairs", invalidate_aa_cache=True)
            require(verify_windows(folder, windows, task, a, b) == len(ids)*5, "missing controls or trials")
            matrix = decisions(windows, {sid: [sid] for sid in ids})
            save(folder/"windows.json", windows)
            save(folder/"verdict.json", matrix)
            for sid, single in matrix["regimes"].items():
                row = single["shapes"][sid]
                if not single["aa_ok"] or max(row["relative_iqrs"]) > .04 or row["status"] not in ("flat", "gain"):
                    issues.append([task, scope, sid, row["status"]])
                elif row["qualified"]:
                    gains.append([task, scope, sid])
            check_scan(folder)
            print(task, scope, "complete", flush=True)
    save(out/"result.json", {"unstable_or_regressed_shapes": issues, "gains": gains,
                             "known_confirmation_pass": not issues and bool(gains),
                             "formal_performance_eligible": False})


if __name__ == "__main__":
    runs = ROOT.parent/"runs"
    confirm(runs/"known", runs/"known_confirmation")
