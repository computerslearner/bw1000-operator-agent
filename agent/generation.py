"""Generate a root source bundle and evaluate it against the registered HCU contract."""
import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.advisor import Advisor
from optimization.candidates import (CandidateStore, FILE_LIMIT, SOURCE_LIMIT, source_name,
                                     validate_entry, write_sources)
from optimization.device_worker import compile_package, input_geometry, score
from optimization.jobs import device_slot
from runner.contract import ROOT, report_run_id
from runner.observation import digest, observation_task
from runner.process import save
from runner.task_registry import get_task_adapter
from runner.weekly import development_inputs

RUNS = ROOT / "results/source_generation"
CONFIG = ROOT / "configs/agent_reduce_sum_thinking.json"
EXAMPLES = {"op01_f32_weekly_v2": "kernels/hcu/reduce_sum_fp32.py"}
SYSTEM = """请从任务契约生成可编译的完整 TileLang HCU 源码。参考函数描述计算语义，
另一算子的设备源码只展示当前版本支持的 TileLang API。入口定义 build(*shape, block=..., threads=...)，
返回可用 (*inputs, output) 调用的已编译内核，覆盖所有有效元素及尾部，输出由调用方分配。
遵循示例的显式 Tensor 签名和编译 API。返回 JSON，files 中给出完整文件，入口可相对导入其他文件。
build_notes 和 reason 写简短说明，不执行构建说明。"""
TEXT = {"type": "string"}
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["entry", "files", "build_notes", "reason"],
          "properties": {"entry": TEXT, "build_notes": TEXT, "reason": TEXT,
                         "files": {"type": "array", "items": {"type": "object",
                                   "required": ["path", "content"], "additionalProperties": False,
                                   "properties": {"path": TEXT, "content": TEXT}}}}}


def read(path):
    return json.loads(path.read_bytes())


def context(adapter):
    rows, policy = adapter.load_contract("all")
    contract = read(adapter.directory / "cases.json")
    reference = adapter.directory / "reference.py"
    example = ROOT / EXAMPLES[adapter.key]
    env = read(ROOT / "env/environment.json")
    plan = read(ROOT / "configs/agent_add_relu.json")["candidates"][0]["plan"]
    task = adapter.task
    return {"task": adapter.metadata, "input_order": task.input_names, "shape_axes": task.dimensions,
            "input_dtype": task.input_dtype, "output_dtype": task.output_dtype, "plan": plan,
            "shapes": contract["shapes"], "tolerance": policy["tolerance"], "reference": reference.read_text(),
            "reference_sha256": digest(reference), "example": example.read_text(),
            "example_path": EXAMPLES[adapter.key], "example_sha256": digest(example),
            "target": {"backend": "hcu", "tilelang": env["tilelang"]["version"],
                       "hip": env["torch"]["hip_version"]}}


def register(task_key, response, directory):
    if not isinstance(response, dict) or set(response) != set(SCHEMA["required"]):
        raise ValueError("incomplete generation response")
    for key in ("entry", "build_notes", "reason"):
        if not isinstance(response[key], str) or not response[key].strip():
            raise ValueError("missing " + key)
    entries = response["files"]
    if not isinstance(entries, list) or not 1 <= len(entries) <= FILE_LIMIT:
        raise ValueError("invalid source file count")
    files = {}
    for item in entries:
        if not isinstance(item, dict) or set(item) != {"path", "content"} or not isinstance(item["content"], str):
            raise ValueError("invalid source file")
        name = source_name(item["path"])
        if name in files:
            raise ValueError("duplicate source file")
        files[name] = item["content"].encode()
    if sum(map(len, files.values())) > SOURCE_LIMIT:
        raise ValueError("source package too large")
    entry = response["entry"].removesuffix(":build")
    validate_entry(entry, files)
    with TemporaryDirectory(dir=directory) as staging:
        root = Path(staging) / "source"
        write_sources(root, files)
        return CandidateStore().register(task_key, root, entry, [name for name in files if name != entry])


def evaluate(work, adapter, candidate, plan, run_id):
    import torch
    torch.set_num_threads(1)
    rows, policy = adapter.load_contract("all")
    device = read(ROOT / "env/environment.json")["device_mapping"]["assigned_pci_bus_id"]
    with device_slot() as slot:
        _, _, inputs = development_inputs(adapter.task, rows)
        ctx = {"task_key": adapter.key, "inputs": inputs, "plan": plan, "device": {"pci_bus_id": device}}
        geometry = input_geometry(adapter.task, inputs)
        timeout = policy["worker_timeout_seconds"]
        package = compile_package(work / "compile", candidate, ctx, timeout, slot, cases=geometry)
        args = ["--task", adapter.key, "--candidate-id", candidate.id, "--scope", "all"]
        for key, value in plan.items():
            args.extend(["--" + key, str(value)])
        path, report = score(work / "score", "runner.evaluate", args, run_id, [package], ctx, timeout, slot)
    if (report.get("source_candidate_id") != candidate.id or report.get("source_manifest_sha256") != candidate.manifest_sha256
            or report.get("plan") != plan):
        raise ValueError("evaluation candidate binding mismatch")
    if report["status"] == "provisional_pass":
        _, timing_rows = observation_task(report, full=True)
        if (report["device"]["pci_bus_id"] != device or report["inputs"] != inputs
                or len(report["timing"].get("shapes", [])) != len(timing_rows)):
            raise ValueError("incomplete full evaluation")
    return path, report


def start(task, *, replay=None, run_id=None):
    adapter = get_task_adapter(task)
    prompt = context(adapter)
    folder = RUNS / report_run_id(run_id)
    folder.mkdir(parents=True, exist_ok=False)
    state = {"id": folder.name, "task": task, "origin": "replay" if replay is not None else "model",
             "plan": prompt["plan"], "model_calls": 0, "stage": "generate", "status": "running"}
    record = folder / "generation.json"
    save(record, state)
    try:
        if replay is None:
            config = read(CONFIG)["model"]
            advisor = Advisor(config, system=SYSTEM, response_schema=SCHEMA)
            state["model_calls"] = 1
            save(record, state)
            started = time.monotonic()
            try:
                response, state["usage"] = advisor.propose(prompt, folder, config["timeout_seconds"])
            finally:
                state["model_seconds"] = time.monotonic() - started
        else:
            response = replay
            save(folder / "replay.json", response)
        state["stage"] = "register"
        candidate = register(task, response, folder)
        state.update(candidate=candidate.id, manifest_sha256=candidate.manifest_sha256,
                     stage="evaluate", evaluation_id=report_run_id())
        save(record, state)
        path, report = evaluate(folder, adapter, candidate, prompt["plan"], state["evaluation_id"])
        state.update(status=report["status"], stage="completed", evaluation=str(path), evaluation_sha256=digest(path))
    except Exception as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save(record, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("start")
    run.add_argument("--task", required=True, choices=sorted(EXAMPLES))
    run.add_argument("--run-id")
    run.add_argument("--replay", type=Path, help="reviewed structured response for pipeline validation")
    commands.add_parser("show").add_argument("run_id")
    args = parser.parse_args()
    if args.command == "show":
        result = read(RUNS / report_run_id(args.run_id) / "generation.json")
    else:
        result = start(args.task, replay=read(args.replay) if args.replay else None, run_id=args.run_id)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if args.command == "show" or result["status"] == "provisional_pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
