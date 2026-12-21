"""V3 contract -> typed choices. Persist the exact model I/O and never retry an unknown dispatch."""

import json
import time
from pathlib import Path

from agent.advisor import Advisor
from optimization.study_runtime import model_slot
from optimization.v3_space import OPS, ROWS, identity, menu, sha
from runner.contract import ROOT
from runner.process import save

SYSTEM = """你负责生成 BW1000 上的 TileLang 算子。按每个公开形状选择一个合法实现，数值和 ABI 不可更改。
选项是可编译程序描述，控制器生成具体源码。算法名后的数字为线程数与每块元素数，mmac 后是 BM、BN、BK。
初版选择合理通用的高效实现，不故意降低性能。优化时参考当前证据和未试机制，优先降低完整调用时延。
不得把假设写成已测硬件事实。返回规定 JSON，每个形状一个选项，另写一句理由和反证条件，限100字。"""
COMPACT_SYSTEM = SYSTEM.split("不得把假设")[0] + "只返回规定 JSON，每个形状一个选项。不要输出理由。"
SEED = 731
CONFIG = json.loads((ROOT / "configs/source_optimization.json").read_bytes())
CONFIG["model"].pop("thinking_token_budget", None)
CONFIG["model"].update(temperature=0.4, max_tokens=768, enable_thinking=False, timeout_seconds=150)
COMPACT_CONFIG = dict(CONFIG)
COMPACT_CONFIG["model"] = dict(CONFIG["model"], max_tokens=256, temperature=0.2)


def read(path):
    return json.loads(path.read_bytes())


def freeze(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != json.loads(json.dumps(obj)):
            raise ValueError(f"frozen input changed: {path}")
    else:
        save(path, obj)
    return obj


def accepted_choices(obj, choices):
    """A malformed answer consumes its slot without ever becoming code."""
    if not isinstance(obj, dict):
        obj = {}
    return {
        sid: obj[sid] if isinstance(obj.get(sid), str) and obj[sid] in allowed else None
        for sid, allowed in choices.items()
    }


def propose(root, task, phase, choices, facts, number, *, compact=False):
    folder = root / "requests" / phase / task
    folder.mkdir(parents=True, exist_ok=True)
    props = {k: {"type": "string", "enum": list(v)} for k, v in choices.items()}
    if not compact:
        props["reason"] = {"type": "string"}
    schema = {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }
    hw = read(root / "hardware.json")["hip_properties"]
    payload = {
        "phase": phase.split("-")[-1],
        "task": task,
        "contract": (ROOT / "tasks" / task / "contract.md").read_text()[:1300],
        "hardware": {
            k: hw[k] for k in ["arch", "wavefront_size", "compute_units", "shared_memory_per_block_bytes"]
        },
        "registered_shapes": {k: ROWS[task][k]["values"] for k in choices},
        "axes": ROWS[task][next(iter(choices))]["axes"],
        "choices": choices,
        "evidence": facts,
    }
    config = COMPACT_CONFIG if compact else CONFIG
    model = Advisor(
        dict(config["model"], seed=SEED + number),
        system=COMPACT_SYSTEM if compact else SYSTEM,
        response_schema=schema,
    )
    request = folder / "request.json"
    if request.exists():
        state = read(folder / "request-state.json")
        response = folder / "response.json"
        if read(request) != model.request_data(payload) or state["request_sha256"] != sha(
            request.read_bytes()
        ):
            raise ValueError("request differs on resume")
        if not response.exists() or sha(response.read_bytes()) != state.get("response_sha256"):
            raise RuntimeError("unknown or changed model response, no redispatch")
        if state["status"] == "parsed":
            obj, _ = model.parse_response(response.read_bytes(), request.stat().st_size)
        else:
            obj = {}
    else:
        with model_slot(
            folder,
            config,
            time.monotonic() + 600,
            "search",
            admission_policy="one_request_when_no_waiters",
            campaign=str(folder / "slot"),
        ):
            try:
                obj, _ = model.propose(payload, folder, 150)
            except (ValueError, KeyError):
                if not (folder / "response.json").exists():
                    raise
                obj = {}
    picked = accepted_choices(obj, choices)
    freeze(folder / "choices.json", picked)
    print(phase, task, picked, flush=True)
    return picked


def generate(root, *, compact=False):
    root = Path(root).resolve()
    config = COMPACT_CONFIG if compact else CONFIG
    freeze(
        root / "contract.json",
        dict(
            schema="bw1000-agent-v3-compact" if compact else "bw1000-agent-v3-dev",
            inputs=identity(),
            seed=SEED,
            hardware=sha((root / "hardware.json").read_bytes()),
            model={k: v for k, v in config["model"].items() if k != "base_url"},
        ),
    )
    result = {}
    for task in OPS:
        choices = {s: menu(task, s) for s in ROWS[task]}
        result[task] = propose(root, task, "generate", choices, {}, 0, compact=compact)
    return freeze(root / "g0.json", result)


if __name__ == "__main__":
    import sys

    generate(Path(sys.argv[1]))
