"""Bounded, feedback-driven selection, with an independent fixed-order control."""

from agent.advisor import Advisor
from agent.generation import read
from agent.source_scoring import receipt
from agent.v2_suite import CONFIG, service
from optimization.shape_program import actions
from runner.process import save

SYSTEM = """你负责在 BW1000 上按形状制定下一轮 TileLang 调度。只能在各形状 available 中选未试过的配置。
输出 routes 和一句 reason，点明本轮重点形状、基于真实测量的预测和反证，禁止虚构实测带宽或占用率。
目标是缩短完整 wall，尽量同时快于 G0 和 PyTorch 1.5 倍。小尺寸注意发射下限。大尺寸优先减少重复访存和串行循环。
profile 仅适用于标明的形状。输入每行是 [维度,G0微秒,PyTorch微秒,G0块数,G0每块线程]。
history 是逐形状 [已试配置,相对G0配对比,最大相对IQR,是否换图]，超过1表示变快。
best 是逐形状暂存的可回退解。围绕有效方向试相邻映射，若退化则换方向。新选择不会覆盖更好的旧解。
mmMxNxK 是256线程MMAC分块，注意输出网格能否覆盖CU及长宽方向复用，融合保留两次FP16舍入。
tTvV 表示T线程每线程V元素，注意总块数、尾部和寄存器。rRtT 表示每块R行每行T线程，列宽>=4096按1024分片否则256，FP32局部累加后归约。
rowT 表示整行T线程，缓存输入，FP32并行统计并复用，长行需控制每线程元素，短行需控制跨wave通信。
每个形状可独立选择。只有下一轮测量才能验证。"""


def available(task, dims, history):
    result = {}
    for key, shape in dims.items():
        tried = {turn["routes"].get(key) for turn in history}
        menu = sorted(set(actions(task, shape)) - tried)
        if menu:
            result[key] = menu
    return result


def validate(routes, options):
    if (not isinstance(routes, dict) or routes.keys() != options.keys()
            or any(name not in options[key] for key, name in routes.items())):
        raise ValueError("missing, repeated or illegal action")


def propose(folder, task, facts, history, pool, fixed):
    dims = {k: r[0] for k, r in facts["shapes"].items()}
    options = available(task, dims, history)
    if not options:
        raise ValueError("no more available schedules")
    if fixed:
        return {k: next(a for a in actions(task, dims[k]) if a in menu)
                for k, menu in options.items()}
    payload = dict(task=task, **facts, available=options,
                   history=[t["observed"] if "observed" in t else
                            dict(rejected=t["routes"], cause=t["failure"]) for t in history],
                   best={k: row["action"] for k, row in pool.items()})
    def obj(properties):
        return dict(type="object", properties=properties, required=list(properties), additionalProperties=False)
    schema = obj(dict(routes=obj({k: {"enum": menu} for k, menu in options.items()}),
                      reason={"type": "string"}))
    config = dict(read(CONFIG)["model"], max_tokens=1800, thinking_token_budget=1024)
    model = Advisor(config, system=SYSTEM, response_schema=schema)
    req, resp = folder/"request.json", folder/"response.json"
    if req.exists():
        state = read(folder/"request-state.json")
        if (state["status"] != "parsed" or receipt(req)["sha256"] != state["request_sha256"]
                or receipt(resp)["sha256"] != state["response_sha256"]
                or read(req) != model.request_data(payload)):
            raise ValueError("unknown or altered model request")
        decision, usage = model.parse_response(resp.read_bytes(), req.stat().st_size)
    else:
        with service(CONFIG, str(folder)):
            decision, usage = model.propose(payload, folder, 600)
    validate(decision["routes"], options)
    if not isinstance(decision["reason"], str) or not decision["reason"].strip():
        raise ValueError("missing schedule hypothesis")
    record = dict(decision=decision, usage=usage, request=receipt(req), response=receipt(resp))
    path = folder/"decision.json"
    if path.exists() and read(path) != record:
        raise ValueError("decision changed")
    save(path, record)
    return decision["routes"]


def shortlist(pool, routes, stats, changed, gates):
    """One paired screen only nominates routes. No promotion until independent confirmation."""
    result = dict(pool)
    observed = {}
    threshold = 1 + max(.05, *(g["min_gain"] for g in gates))
    for k, action in routes.items():
        row = stats[k]
        speed = row["speedup"]
        iqr = max(row[s]["relative_iqr"] for s in ("candidate", "reference"))
        observed[k] = [action, round(speed, 4), round(iqr, 4), k in changed]
        if (k in changed and iqr <= .1 and speed >= threshold and all(g["stable"] for g in gates)
                and (k not in pool or speed > pool[k]["screen"])):
            result[k] = dict(action=action, screen=speed)
    return result, observed
