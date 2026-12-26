"""Matched L04 scheduling trials with an invariant FP32 tree."""
import time
from agent.advisor import Advisor
from agent.source_scoring import receipt
from optimization.reduce_schedule import ADD, LOAD, STATEMENTS, encode, fixed
from optimization.study_runtime import model_slot
from runner.contract import ROOT
from runner.process import save

LAYOUTS = ("mirror", "half", "fold")
CONTEXT = """为 BW1000 Wave64 的 L04 写 TileLang 内层源代码。目标是降低完整调用 wall_us。
父核每线程连续读取 8 个 FP16，8 轮。保持 FP32 求和顺序。历史先做波内归约的版本有超差。
mirror 是 128 线程双向共享，half 只让高半写共享，fold 用 64 线程分别计算两个半行再合并。
本轮布局已固定，只优化各片加载与累加的交错，平衡并发加载与寄存器压力。历史代码中数字表示加载片号，
abcdefgh 表示按顺序累加第 0..7 片。kernel_us 独立采集。L2 命中率不能证明带宽饱和。
"""
SYSTEM = CONTEXT + """输出 JSON，lines 为 T.vectorized(8) 循环体中的 16 行完整源码，逐字使用给定 load 和 add 各一次。
任意调整加载顺序，先加载再使用，add 必须依次 0..7。reason 为一句可证伪预测。"""
SLOT_SYSTEM = CONTEXT + """每片 i 在第 i 次累加时使用。请决定每片提前到哪次累加前加载。
返回 JSON 的 slots 对象，p0..p7 分别填 0 到 i 的整数，0 表示首次累加前，i 表示使用前。
同一位置的加载按片号递增。reason 为一句可证伪预测。"""


def slot_lines(slots):
    """Give each load exactly one legal insertion point, preserving FP32 order."""
    if not isinstance(slots,dict) or set(slots) != {f"p{i}" for i in range(8)}:
        raise ValueError("expected all eight slots")
    groups = [[] for _ in ADD]
    for i, line in enumerate(LOAD):
        pos = slots[f"p{i}"]
        if type(pos) is not int or not 0 <= pos <= i:
            raise ValueError("load would miss its consumer")
        groups[pos].append(line)
    return [line for group, add in zip(groups,ADD) for line in (*group,add)]


def configure(plan, start, original=None):
    if not original or not start.get("launch_binding"):
        raise ValueError("unverified G0 package")
    case = original["cases"]["2048x8192"]
    graph = case["graph"]
    if (case["io"] != [[[2048,8192],"float16"],[[2048,1],"float32"]]
            or len(graph["calls"]) != 1 or graph["workspace"]
            or original["plan"] != {"block":256,"threads":128}):
        raise ValueError("incompatible L04 contract")
    call = graph["calls"][0]
    plan["order_check"] = {"g0_source":start["source_sha256"], "package":start["package"],
                           "launch":call, "required":"G0 bitwise parity before timing"}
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
    system, field = SYSTEM, "lines"
    if plan.get("load_slots"):
        system, field = SLOT_SYSTEM, "slots"
        choices = {f"p{i}":{"type":"integer","enum":list(range(i+1))} for i in range(8)}
        del schema["properties"]["lines"]
        schema["properties"]["slots"] = {"type":"object","properties":choices,
                                         "required":list(choices),"additionalProperties":False}
        schema["required"] = [field,"reason"]
        del payload["load"], payload["add"]
    model = {**config["model"],"max_tokens":1600,"thinking_token_budget":640}
    folder = work / "model"
    save(work / "options.json", payload)
    with model_slot(ROOT / "results/source_optimization", config, deadline, "search",
                    admission_policy="one_request_when_no_waiters", campaign=str(folder)):
        decision, usage = Advisor(model, system=system, response_schema=schema).propose(
            payload, folder, deadline-time.monotonic())
    record = {"decision":decision, "usage":usage, "layout":layout}
    try:
        if (not isinstance(decision,dict) or set(decision) != {field,"reason"}
                or not isinstance(decision["reason"],str) or not decision["reason"].strip()):
            raise ValueError("expected a snippet and a prediction")
        lines = slot_lines(decision[field]) if field == "slots" else decision[field]
        name = encode(layout,lines)
    except ValueError as exc:
        save(folder / "decision.json",dict(record,error=str(exc)))
        return {}
    save(folder / "decision.json",dict(record,schedule=name))
    return {"L04":name}
