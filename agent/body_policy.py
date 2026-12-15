"""Model-authored TileLang body experiments on a frozen function and interface."""
import ast
from pathlib import Path

from agent.advisor import Advisor
from agent.generation import read
from agent.inherited_search import open_trial
from agent.source_scoring import bound, receipt
from agent.source_workflow import proposal_patch
from agent.v2_suite import CONFIG, service
from optimization.body_edit import rewrite, route, split_region
from runner.contract import ROOT
from runner.process import save

CASES = {"layer": ("layernorm_compat_v1", "L04"), "tail": ("matmul_v1", "M04"),
         "fused-tail": ("matmul_bias_silu_v1", "M04"),
         "wide": ("matmul_bias_silu_v1", "L03"), "tall": ("matmul_bias_silu_v1", "L04")}
SYSTEM = """你为 BW1000 gfx936 编写完整 TileLang 计算片段。仅返回 JSON。body 为替换 editable 的 Python 源码字符串，
首行顶格，内部四空格缩进，ASCII，不含注释、函数、导入、外层 T.Kernel、反引号或省略号。系统保留接口、启动和只读部分。
只写合法 T.* 调用，不用 Python 累加标量归约。不得修改输入。必须提出新的可运行实现，不能只改变量名。
hypothesis 只写一句具体预测。按实测修正，每轮只改一个主要机制。目标为完整调用快于当前版本且严格超过 PyTorch 1.5 倍。"""
LAYER = """参考 Triton LayerNorm 前向的并行中心化两次归约。当前每行一个块，行号 row，N=8192。
用 T.alloc_fragment((N,), "float32")，for j in T.Parallel(N)，T.reduce_sum(data, total, dim=0, clear=True)。
结果缓冲区形状 (1,) 用 [0] 读取。X, Gamma, Beta 是 float16。FP32 均值，方差必须先减均值再平方，
分母为 N，eps=1e-5，T.rsqrt，缩放加偏置后写 Y[row,j] 为 float16。尝试减少重读、临时片段和寄存器。
只输出 with 内部全部语句，threads 从允许值中选。"""
TAIL = """参考 TileLang GEMM 和 Triton 边界映射。m,n,k=257,1025,513。只替换 ko 循环及其内部。
acc 已清零。保持 T.gemm(a,b,acc)，只累加前512项，受保护的后处理另加第513项。
首选尝试把内部块判断提到整个 K 循环外，边界块可把越界行列映射到合法行列，输出已有保护。
不得越界读。也可试分离连续部分、不同搬运或 T.Pipelined(steps,num_stages=2)。"""
LONG = """参考 TileLang GEMM 及 CK 多输入后处理。保持 T.gemm 的 FP32 计算与 FP32 acc。
只替换 ko 循环。试 FP16 共享暂存，再用 T.Parallel 显式 T.Cast 到 FP32 fragment，随后 T.gemm。
所有尺寸整除。若转换代价过高，换用 FP32 共享加载加 T.Pipelined(steps,num_stages=2) 等不同路线。
后处理和两处 float16 舍入已锁定。"""


def context(root, key, out):
    task, shape = CASES[key]
    t = open_trial(root.resolve()/task)
    refs = {}
    for arm in ("feedback", "fixed"):
        ref = receipt(t.out/arm/"result.json")
        data = read(bound(ref))
        if data["protocol"] != t.protocol or data["g0"] != t.g0 or data["arm"] != arm:
            raise ValueError("unbound comparison arm")
        cid = data["final"]
        proof = data["attempts"][-1]["checks"][0]
        report = read(bound(proof))
        if report["source_candidate_id"] != cid or report["status"] != "provisional_pass":
            raise ValueError("unconfirmed prior")
        refs[arm] = dict(result=ref, cid=cid, graph=data["graphs"][shape])
        t.state["candidates"][cid] = dict(evaluation=proof)
    t.out = out.resolve()
    t.target, t.key, t.priors = shape, key, refs
    t.anchor = t.g0 if key == "layer" else refs["feedback"]["cid"]
    t.anchor_src = t.store.load(t.anchor).files["generated.py"].decode()
    t.part = split_region(t.anchor_src,t.dims[shape])
    return t


def policy_plan(t):
    return dict(task=t.task, target=t.target, g0=t.g0, anchor=t.anchor, prior=t.priors,
                body_hash=t.part["sha256"], budget=3, pci=t.pci, protocol=t.protocol,
                code=[receipt(p) for p in [Path(__file__),ROOT/"optimization/body_edit.py",CONFIG]],
                formal_performance_eligible=False)


def prompt(t, arm, prior, current, profile):
    k = t.target
    p = t.part
    layer = t.key == "layer"
    threads = [64,128,256,512] if layer else [ast.literal_eval(ast.parse(p["call"],mode="eval").body.args[-1])]
    fields = dict(hypothesis=dict(type="string"),threads=dict(type="integer",enum=threads),
                  body=dict(type="string"))
    schema = dict(type="object",properties=fields,required=list(fields),additionalProperties=False)
    source = p["prefix"] + " "*p["indent"] + "# editable\n" + p["suffix"]
    data = dict(task=t.task, target=k, dimensions=t.dims[k], hardware=t.facts["hardware"],
                mechanism=LAYER if layer else TAIL if k=="M04" else LONG,
                anchor=t.anchor, call=p["call"], frozen=source, editable=p["body"],
                attempt=1+len(prior), prior=[])
    if not layer:
        data["dtype"] = "float32" if t.task.startswith("matmul_bias") else "float16"
        data["dtype_rule"] = "两个 T.gemm 乘数的类型均为 dtype，不可改为另一个精度。"
        data["g0"] = route(t.parent.files["generated.py"].decode(), t.dims[k])["code"]
    for step in prior:
        entry = dict(proposal=step.get("proposal"),error=step.get("error"))
        if arm == "feedback":
            entry["observation"] = step.get("observed")
            entry["candidate"] = step.get("candidate")
        data["prior"].append(entry)
    if arm == "feedback" and prior:
        data["winner"] = current
        data["profile"] = profile
        for step in prior:
            if current == step.get("candidate"):
                data["editable"] = step["proposal"]["body"]
                data["current_threads"] = step["proposal"]["threads"]
    return data, schema


def propose(t, arm, folder, prior, current, profile=None):
    payload,schema = prompt(t,arm,prior,current,profile)
    folder.mkdir(parents=True,exist_ok=True)
    advisor=Advisor(dict(read(CONFIG)["model"],max_tokens=2600,thinking_token_budget=640),
                    system=SYSTEM,response_schema=schema)
    row=dict(turn=len(prior)+1)
    try:
        req=folder/"request.json"
        if req.exists():
            state=read(folder/"request-state.json")
            if (read(req)!=advisor.request_data(payload) or state["request_sha256"]!=receipt(req)["sha256"]
                    or state.get("response_sha256")!=receipt(folder/"response.json")["sha256"]):
                raise RuntimeError("unresolved or changed dispatch")
            proposal,_=advisor.parse_response((folder/"response.json").read_bytes(),req.stat().st_size)
        else:
            with service(CONFIG,str(folder)):
                proposal,_=advisor.propose(payload,folder,600)
    except ValueError:
        if read(folder/"request-state.json")["status"]!="invalid_response":
            raise
        return dict(**row,error="invalid or truncated JSON; use shorter source")
    row.update(proposal=proposal,request=receipt(req),response=receipt(folder/"response.json"))
    try:
        if (not isinstance(proposal,dict) or set(proposal)!=set(schema["required"])
                or not isinstance(proposal["hypothesis"],str) or not proposal["hypothesis"].strip()
                or proposal["threads"] not in schema["properties"]["threads"]["enum"]):
            raise ValueError("invalid body proposal")
        code=rewrite(t.anchor_src,t.dims[t.target],t.part["sha256"],proposal["body"],proposal["threads"])
        reason=proposal["hypothesis"]
        spec=dict(action="patch",hypothesis=reason,reason=reason,expected_observation=reason,
                  falsification="independent comparison fails",evidence_ids=[t.anchor],
                  edits=[dict(path="generated.py",before=t.anchor_src,after=code)])
        patch=proposal_patch(spec,{"generated.py":t.anchor_src.encode()},[t.anchor],
                             allow_patch=True,infer_line_endings=True)
        cid=t.store.apply(t.task,t.anchor,patch,shape_spec=t.base["shape_spec"]).id
        if cid in {s.get("candidate") for s in prior}:
            raise ValueError("repeated candidate")
        row["candidate"]=cid
    except (ValueError,SyntaxError,TypeError) as exc:
        row["error"]=str(exc)[:300]
    return row
