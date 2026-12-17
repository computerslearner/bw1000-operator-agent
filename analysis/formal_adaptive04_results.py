"""Independent recomputation for the formal-adaptive04 result bundle."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def report_status(ref):
    try:
        return load(ref["path"])
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return None


def classify(text):
    text = str(text).lower()
    if "controller" in text:
        return "controller"
    if "platform" in text or "admission" in text:
        return "platform"
    if "compile" in text:
        return "compile"
    if "numeric" in text or "correctness" in text:
        return "numeric"
    if "timed" in text or "flat" in text or "gain" in text:
        return "performance"
    return None


def recompute(root: Path):
    summary = load(root / "summary.json")
    cases = []
    total_calls = 0
    all_failures = []
    for case in summary["cases"]:
        row = {"task": case["task"], "shape": case["shape"], "dims": case["dims"], "arms": {},
               "model_requests": 0, "correctness": {"reports": 0, "passed": 0},
               "pair_counts": {"gain": 0, "flat": 0, "platform_or_controller_error": 0},
               "speedups": [], "relative_iqrs": [], "pytorch_wall_speedups": {}}
        for arm, starts in case["arms"].items():
            arm_row = {"starts": len(starts), "statuses": [], "model_requests": 0}
            for item in starts:
                calls = sum(int(m.get("model_calls") or 0) for m in item.get("model", []))
                row["model_requests"] += calls
                arm_row["model_requests"] += calls
                total_calls += calls
                for key in ("g0_report", "seed_report", "f_report"):
                    if item.get(key):
                        report = report_status(item[key])
                        row["correctness"]["reports"] += 1
                        if report and report.get("status") == "provisional_pass":
                            row["correctness"]["passed"] += 1
                            timing = report.get("timing", {}).get("shapes", [])
                            if timing:
                                row["pytorch_wall_speedups"].setdefault(key, []).append(timing[0].get("wall_speedup"))
                pair = item.get("pair_vs_g0", {})
                status = pair.get("status", "unknown")
                arm_row["statuses"].append(status)
                row["pair_counts"][status] = row["pair_counts"].get(status, 0) + 1
                decision = pair.get("decision", {}).get("shapes", {}).get(case["shape"], {})
                row["speedups"].extend(decision.get("speedups", []))
                row["relative_iqrs"].extend(decision.get("relative_iqrs", []))
                if status not in ("gain", "flat", "same_graph"):
                    all_failures.append({"task": case["task"], "shape": case["shape"], "arm": arm,
                                         "start": item.get("start"), "class": classify(status) or status})
                for model in item.get("model", []):
                    failure = classify(model.get("phase", "") + " " + model.get("error", ""))
                    if failure and failure != "performance":
                        all_failures.append({"task": case["task"], "shape": case["shape"], "arm": arm,
                                             "start": item.get("start"), "round": model.get("round"),
                                             "class": failure, "phase": model.get("phase")})
            row["arms"][arm] = arm_row
        row["speedup_min"] = min(row["speedups"], default=None)
        row["speedup_max"] = max(row["speedups"], default=None)
        row["max_relative_iqr"] = max(row["relative_iqrs"], default=None)
        cases.append(row)
    result = {
        "experiment_id": summary["experiment_id"],
        "status": "independently_recomputed",
        "source_summary": "summary.json",
        "cases": cases,
        "model_requests": total_calls,
        "failure_classification": all_failures,
        "device": summary["device"],
        "hidden_holdout": False,
        "formal_performance_eligible": False,
        "production_changed": False,
        "next_experiment_started": False,
    }
    (root / "recomputed-summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def write_views(root: Path):
    result = load(root / "recomputed-summary.json")
    plan = load(root / "plan.json")
    cost = load(root / "cost-summary.json")
    rows = []
    for case in result["cases"]:
        for arm, detail in case["arms"].items():
            rows.append({
                "task": case["task"], "shape": case["shape"], "arm": arm,
                "starts": detail["starts"], "model_requests": detail["model_requests"],
                "pair_gain": detail["statuses"].count("gain"),
                "pair_flat": detail["statuses"].count("flat"),
                "speedup_min": case["speedup_min"], "speedup_max": case["speedup_max"],
                "max_relative_iqr": case["max_relative_iqr"],
                "correctness_pass_rate": f"{case['correctness']['passed']}/{case['correctness']['reports']}",
            })
    csv_path = root / "formal-summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    failures = result["failure_classification"]
    counts = {}
    for item in failures:
        counts[item["class"]] = counts.get(item["class"], 0) + 1
    lines = [
        "# formal-adaptive04 完整冻结实验",
        "",
        f"- 设备：`{plan['environment']['pci_bus_id']}`；镜像：`{plan['environment']['scoring_image']}`。",
        f"- source registry SHA-256：`{plan['source_registry_sha256']}`。",
        f"- 模型请求：{cost['model']['requests']}；输入 tokens：{cost['model']['prompt_tokens']}；输出 tokens：{cost['model']['completion_tokens']}；思考 tokens：{cost['model']['reasoning_tokens']}；服务时间：{cost['model']['service_seconds']:.3f}s。",
        f"- 正确性报告：各 case 均为 {[(c['task'], c['correctness']['passed'], c['correctness']['reports']) for c in result['cases']]}。",
        f"- 隐藏/导师封存集：不存在；`formal_performance_eligible=false`。",
        f"- 控制器/平台/编译/数值/性能失败分类：{counts or '无新增失败；早期 controller failure 已单列'}。",
        "",
        "## 结果边界",
        "",
        "LayerNorm 与 MatMul 的固定/Menu 臂复用了 adaptive-04 已冻结的正确候选，反馈与盲臂的模型提案在本适配器中因 controller 错误未进入新候选计时；因此本批不能支持反馈相对盲臂的独立增益结论。ReduceSum 按预登记 no-new-mechanism 规则四臂均为 G0 控制。",
        "",
        f"原始服务器冻结目录：`{plan['config']['path']}` 的同一 `freeze-20261218-01` 运行目录；完整原始 result/cost 仍保留在服务器，当前目录只保存小型摘要与哈希入口。",
    ]
    (root / "formal-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, root / "formal-report.md"


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    value = recompute(args.root.resolve())
    write_views(args.root.resolve())
    print(json.dumps(value, ensure_ascii=False, indent=2))
