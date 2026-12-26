"""Compact model ordering of a frozen row grouping menu, without model-authored code."""
import time

from agent.advisor import Advisor
from optimization.study_runtime import model_slot
from runner.contract import ROOT
from runner.process import save

SYSTEM = """你是 BW1000 ReduceSum 优化决策者。只从列出的候选中选一个优先实测。
同一参数用于两个目标，最终逐形状独立取舍。结合每个目标各自的实测 Profile、历史 A/B 及当前最佳，
优先挑选有机会改善完整调用的配置。假设必须可证伪。没有带宽、occupancy 计数器时不要声称实测。
只比较相同 launcher。dual_target_us 是相对两个基准都达 1.5 倍的目标，required_logical_GBps 是所需逻辑吞吐。
若核时间小于目标而完整调用超标，考虑启动和网格调度开销，不直接相减不同计时。
每个配置按每块行数和每行线程数编排。总线程数为二者乘积。每轮256列、全行覆盖、FP32累加，
只改行映射。输出 JSON，choice 为候选键，evidence 为最重要的目标形状编号，reason 为一句预测。"""


def order_one(folder, config, choices, facts, history, best, deadline):
    menu = {f"r{rows}t{threads}": (rows, threads) for rows, threads in choices}
    payload = {"targets": facts, "available": menu, "measured": history, "best": best,
               "stage": "parallel_mapping", "role": "plan", "objective": "full call wall"}
    return choose(folder, config, menu, payload, SYSTEM, deadline)


def choose(folder, config, menu, payload, system, deadline):
    facts = payload["targets"]
    schema = {"type": "object", "properties": {"choice": {"enum": list(menu)},
              "reason": {"type": "string"}, "evidence": {"enum": list(facts)}},
              "required": ["choice", "reason", "evidence"], "additionalProperties": False}
    folder.mkdir(parents=True, exist_ok=True)
    model = {**config["model"], "max_tokens": 1800, "thinking_token_budget": 1024}
    advisor = Advisor(model, system=system, response_schema=schema)
    if (folder / "request.json").exists():
        import json
        from runner.observation import digest
        state = json.loads((folder / "request-state.json").read_bytes())
        if (state["status"] != "parsed" or state["request_sha256"] != digest(folder / "request.json")
                or state["response_sha256"] != digest(folder / "response.json")
                or json.loads((folder / "request.json").read_bytes()) != json.loads(json.dumps(advisor.request_data(payload)))):
            raise ValueError("unresolved or changed model request")
        parsed, _ = advisor.parse_response((folder / "response.json").read_bytes(), (folder / "request.json").stat().st_size)
        if parsed != json.loads((folder / "decision.json").read_bytes())["decision"]:
            raise ValueError("decision changed")
        return menu[parsed["choice"]]
    with model_slot(ROOT / "results/source_optimization", config, deadline, "search",
                    admission_policy="one_request_when_no_waiters", campaign=str(folder)):
        decision, usage = advisor.propose(payload, folder, deadline-time.monotonic())
    if (decision.get("choice") not in menu or decision.get("evidence") not in facts
            or not isinstance(decision.get("reason"), str) or not decision["reason"].strip()):
        raise ValueError("invalid model decision")
    save(folder / "decision.json", {"decision": decision, "usage": usage})
    return menu[decision["choice"]]
