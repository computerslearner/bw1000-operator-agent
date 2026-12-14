"""Matched L04 scheduling trials with an invariant FP32 tree."""
import time
from agent.advisor import Advisor
from agent.source_scoring import receipt
from optimization.reduce_schedule import ADD, LOAD, PARENT_SHA, STATEMENTS, encode, fixed
from optimization.study_runtime import model_slot
from runner.contract import ROOT
from runner.process import save

LAYOUTS = ("mirror", "half", "fold")
SYSTEM = """为 BW1000 Wave64 的 L04 写 TileLang 内层源代码。目标是降低完整调用 wall_us。
父核每线程连续读取 8 个 FP16，8 轮。保持 FP32 求和顺序。历史先做波内归约的版本有超差。
mirror 是 128 线程双向共享，half 只让高半写共享，fold 用 64 线程分别计算两个半行再合并。
本轮布局已固定，只优化各片加载与累加的交错，平衡并发加载与寄存器压力。历史代码中数字表示加载片号，
abcdefgh 表示按顺序累加第 0..7 片。kernel_us 独立采集。L2 命中率不能证明带宽饱和。
输出 JSON，lines 为 T.vectorized(8) 循环体中的 16 行完整源码，逐字使用给定 load 和 add 各一次。
任意调整加载顺序，先加载再使用，add 必须依次 0..7。reason 为一句可证伪预测。"""


def configure(plan, start):
    if start["source_sha256"] != PARENT_SHA or not start["launch_binding"]:
        raise ValueError("unverified FP32 tree")
    plan.update(menu=list(LAYOUTS), fixed_batch=4, limit=len(LAYOUTS), target="L04")
    plan["sources"].extend(receipt(ROOT / path) for path in
                           ("agent/reduce_stream.py","optimization/reduce_schedule.py",
                            "optimization/reduce_parity.py"))


def propose(work, config, plan, history, deadline):
    layout = plan["menu"][len(history)]
    if plan["fixed"]:
        return {"L04":fixed(layout,plan["fixed_batch"])}
    facts = plan["facts"]["L04"]
    payload = {"shape":facts["shape"], "wall_us":facts["wall_us"], "kernel_us":facts["kernel_us"],
               "l2_hit_pct":plan["diagnosis"]["shapes"]["L04"]["prompt"]["l2_hit_pct"],
               "layout":layout, "load":LOAD, "add":ADD, "history":[
                   {"code":h["mapping"].get("L04"), **h["feedback"]["L04"]} for h in history]}
    schema = {"type":"object","properties":{
        "lines":{"type":"array","minItems":16,"maxItems":16,"items":{"enum":list(STATEMENTS)}},
        "reason":{"type":"string"}},"required":["lines","reason"],"additionalProperties":False}
    model = {**config["model"],"max_tokens":1600,"thinking_token_budget":640}
    folder = work / "model"
    save(work / "options.json", payload)
    with model_slot(ROOT / "results/source_optimization", config, deadline, "search",
                    admission_policy="one_request_when_no_waiters", campaign=str(folder)):
        decision, usage = Advisor(model, system=SYSTEM, response_schema=schema).propose(
            payload, folder, deadline-time.monotonic())
    record = {"decision":decision, "usage":usage, "layout":layout}
    try:
        if (not isinstance(decision,dict) or set(decision) != {"lines","reason"}
                or not isinstance(decision["reason"],str) or not decision["reason"].strip()):
            raise ValueError("expected a snippet and a prediction")
        name = encode(layout,decision["lines"])
    except ValueError as exc:
        save(folder / "decision.json",dict(record,error=str(exc)))
        return {}
    save(folder / "decision.json",dict(record,schedule=name))
    return {"L04":name}
