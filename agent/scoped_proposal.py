"""Shape-specific source tasks and separate, schema-constrained scheduling turns."""
from agent.advisor import Advisor
from agent.generation import read
from agent.source_scoring import receipt
from agent.v2_suite import CONFIG,service
from optimization.exploration_policy import TAIL,regions,region_body

HINTS={
 "tail":"仅提交内部块的完整K循环。尝试FP16共享暂存、双级流水、手工逐元素转片段。主区用连续切片拷贝。边缘由框架保留。",
 "fused-tail":"仅提交内部块的完整K循环。现在直读到FP32。试用FP16共享暂存其中一个或两个操作数，再显式逐元素转为FP32片段。边缘由框架保留。",
 "wide":"B跨行块复用。改变一个操作数的缓存方式，试只暂存B，A直接读取到FP32片段。保持完整K覆盖。",
 "tall":"A跨列块复用。改变一个操作数的缓存方式，试只暂存A，B直接读取到FP32片段。保持完整K覆盖。",
 "aligned":"保持FP16乘数，设计一个主循环改善A或B复用。不要改变舍入。",
 "layer":"比较重读与缓存。试合并居中和平方计算，写回从X重读后减均值。X[row,j]、Gamma[j]、Beta[j]是FP16。用FP32计算，方差均值加1e-5，输出FP16。"}
CODE = """你为BW1000 gfx936设计一次TileLang源码实验。返回hypothesis和body，禁止复制原文。body只含editable范围内完整替换，ASCII，首行顶格，禁止注释、import、函数定义。
允许 T.alloc_fragment、T.alloc_shared、T.copy、T.Parallel、T.Cast、T.float32、T.reduce_sum、T.rsqrt、T.serial、T.Pipelined、T.gemm。禁止T.FullRow、T.cast、嵌套T.Parallel，二维搬运须用for i,j in T.Parallel(bm,bk)。
若为矩阵乘，K循环必须遍历steps，末句为T.gemm(a,b,acc)，不清零不写回。共享到片段用逐元素显式赋值。只有普通矩阵乘tail、aligned的乘数是FP16，融合乘数是FP32。"""
SCHEDULE = """依据给出的形状、已试机制和设备信息，选择一个available里的合法映射。只输出launch和一句可检验的hypothesis，不返回源码。保持当前计算精度。GROUP是相邻行块分组，BK是K分片长度，TILE改变输出块，THREADS改变线程数。"""


def prepare(key,payload,parent):
    options = {k:v for k,v in payload["available"].items() if k not in ("SOURCE","MAIN")}
    coding = (payload["round"]==1 or payload["scope"]=="interior" or "repair" in payload or not options
              or (payload["round"]==2 and payload["attempts"][-1].get("error")))
    props = {"hypothesis":{"type":"string"}}
    packet = dict(payload)
    if coding:
        system = CODE+(HINTS[key] if "repair" not in packet else "")
        props["body"] = {"type":"string"}
        packet.pop("available")
        region = regions(parent.body) if key in TAIL else None
        if region:
            packet.update(scope="interior",editable=region_body(region))
        if "repair" in packet:
            system += "只对当前可编辑范围执行repair。保留数值契约和其他路径。"
        if payload["round"]>1 and payload["attempts"][-1].get("error"):
            system += "上次若重复，必须切换搬运路径，禁止只改名。若语法失败，改用上述合法指令。"
    else:
        packet.update(available=options)
        for attempt in packet["attempts"]:
            attempt.pop("failed_body",None)
        props["launch"] = {"type":"string","enum":sorted(options)}
        system = SCHEDULE
    return packet,system,dict(type="object",properties=props,required=list(props),additionalProperties=False)


def ask(work,key,payload,parent):
    packet,system,schema = prepare(key,payload,parent)
    coding = "body" in schema["properties"]
    advisor = Advisor(dict(read(CONFIG)["model"],max_tokens=3072 if coding else 720,
                      thinking_token_budget=384 if coding else 192,compact_vllm_json=True),
                      system=system,response_schema=schema)
    req = work/"request.json"
    if req.exists():
        state = read(work/"request-state.json")
        if (state["status"] not in ("parsed","invalid_response") or read(req)!=advisor.request_data(packet)
                or any(receipt(work/(k+".json"))["sha256"]!=state[k+"_sha256"] for k in ("request","response"))):
            raise RuntimeError("unresolved or changed dispatch")
        response = advisor.parse_response((work/"response.json").read_bytes(),req.stat().st_size)[0]
    else:
        with service(CONFIG,str(work)):
            response = advisor.propose(packet,work,600)[0]
    if not isinstance(response,dict) or set(response)!=set(schema["required"]):
        raise ValueError("wrong response schema")
    if coding:
        return response | {"launch":"SOURCE" if payload["scope"]=="interior" or packet["scope"]!="interior" else "MAIN"}
    if response["launch"] not in packet["available"]:
        raise ValueError("invalid mapping")
    return response | {"body":""}
