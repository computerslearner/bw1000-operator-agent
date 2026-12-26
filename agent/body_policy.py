"""Model-authored TileLang body experiments on a frozen function and interface."""
import hashlib
from pathlib import Path

from agent.advisor import Advisor
from agent.generation import read
from agent.inherited_search import open_trial
from agent.source_scoring import bound, receipt
from agent.source_workflow import proposal_patch
from agent.v2_suite import CONFIG, service
from optimization.body_edit import launch, rewrite, route, signature, split_region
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


def parent_view(t, arm, prior, current):
    """Verify the visible body against the immutable-anchor replay before dispatch."""
    parent = current if arm == "feedback" else (t.delivery if getattr(t,"seed_row",None) else t.anchor)
    base = launch(t.part) if t.key != "layer" else [1]
    body, tile, threads = t.part["body"], base[:-1] or None, base[-1]
    if parent != t.anchor:
        row = next((s for s in reversed(prior) if s.get("candidate")==parent), None)
        if row is None and parent==getattr(t,"delivery",None):
            row = getattr(t,"seed_row",None)
        if not row:
            raise ValueError("unknown parent")
        body, threads = row["proposal"]["body"], row["proposal"]["threads"]
        tile = row.get("tile",tile)
        if hasattr(t,"store"):
            if row.get("signature") and row["signature"]!=signature(body,threads,tile):
                raise ValueError("parent fragment digest mismatch")
            replay = rewrite(t.anchor_src,t.dims[t.target],t.part["sha256"],body,threads,tile)
            if replay.rstrip() != t.store.load(row["candidate"]).files["generated.py"].decode().rstrip():
                raise ValueError("parent replay mismatch")
    return dict(parent=parent, editable=body, current_threads=threads, current_tile=tile,
                fragment_sha256=hashlib.sha256(body.encode()).hexdigest())


def prompt(t, arm, prior, current, profile):
    k = t.target
    p = t.part
    layer = t.key == "layer"
    threads = [64,128,256,512] if layer else [128,256]
    fields = dict(hypothesis=dict(type="string"),threads=dict(type="integer",enum=threads))
    if not layer:
        fields["tile"] = dict(type="string",enum=[f"{m}x{n}x{b}" for m,n in
            [(32,64),(64,32),(64,64),(64,128),(128,64),(128,128)] for b in [16,32,64]])
    fields["body"] = dict(type="string")
    schema = dict(type="object",properties=fields,required=list(fields),additionalProperties=False)
    source = p["prefix"] + " "*p["indent"] + "# editable\n" + p["suffix"]
    data = dict(task=t.task, target=k, dimensions=t.dims[k], hardware=t.facts["hardware"],
                mechanism=LAYER if layer else TAIL if k=="M04" else LONG,
                anchor=t.anchor, anchor_call=p["call"], frozen=source,
                **parent_view(t,arm,prior,current),
                attempt=1+len(prior), prior=[])
    if not layer:
        data["tile_rule"]="通过tile与threads调整启动。BMxBNxBK，32边只用128线程，LDS最多64KiB。使用变量bm,bn,bk,steps。"
        if k=="M04":
            data["coverage"]="steps=512//bk，必须覆盖 [0,512)。末行列先加 lane 再截断，不能平移整块。"
        elif t.key=="tall":
            data["focus"]=("本轮只检验单级FP16暂存加显式FP32转换，固定128x128x16与256线程。"
                           "使用T.serial(steps)，不得同时引入流水或改变分块。" if not prior else
                           "若单级暂存无益，试128x64或64x128隔离并行度影响，避免同时改变多个因素。")
        data["dtype"] = "float32" if t.task.startswith("matmul_bias") else "float16"
        data["dtype_rule"] = ("只允许 T.gemm(a,b,acc) 三个位置参数，禁止 dtype、transpose 等关键字。"
                              "两个输入均为 "+data["dtype"]+"。暂存类型不符时用T.Parallel逐元素显式转换到同类型fragment。")
        data["g0"] = route(t.parent.files["generated.py"].decode(), t.dims[k])["code"]
    for step in prior:
        entry = dict(proposal=step.get("proposal"),error=step.get("error"))
        if arm == "feedback":
            entry["observation"] = step.get("observed")
            entry["candidate"] = step.get("candidate")
        data["prior"].append(entry)
    if arm == "feedback":
        data["winner"] = current
        data["profile"] = profile
        if hasattr(t,"delivery"):
            data["compare_to"]=t.delivery if not prior else prior[-1]["incumbent"]
            data["initial_vs_torch"]=t.initial_speedup
    return data, schema


def propose(t, arm, folder, prior, current, profile=None):
    payload,schema = prompt(t,arm,prior,current,profile)
    folder.mkdir(parents=True,exist_ok=True)
    advisor=Advisor(dict(read(CONFIG)["model"],max_tokens=2600,thinking_token_budget=640,compact_vllm_json=True),
                    system=SYSTEM,response_schema=schema)
    row=dict(turn=len(prior)+1,anchor=t.anchor,model_parent=payload["parent"],
             parent_fragment=payload["fragment_sha256"],
             challenger_base=prior[-1]["incumbent"] if prior and "incumbent" in prior[-1]
                 else getattr(t,"delivery",current))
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
        return dict(**row,error="invalid or truncated JSON; use shorter source",
                    request=receipt(req),response=receipt(folder/"response.json"))
    row.update(proposal=proposal,request=receipt(req),response=receipt(folder/"response.json"))
    try:
        if (not isinstance(proposal,dict) or set(proposal)!=set(schema["required"])
                or not isinstance(proposal["hypothesis"],str) or not proposal["hypothesis"].strip()
                or proposal["threads"] not in schema["properties"]["threads"]["enum"]):
            raise ValueError("invalid body proposal")
        if len(proposal["hypothesis"].strip())<6:
            raise ValueError("state a specific testable effect")
        tile = None
        if t.key!="layer":
            if proposal["tile"] not in schema["properties"]["tile"]["enum"]:
                raise ValueError("invalid tile")
            tile = [int(x) for x in proposal["tile"].split("x")]
        row["tile"]=tile
        row["signature"]=signature(proposal["body"],proposal["threads"],tile)
        if row["signature"] in {s.get("signature") for s in prior}:
            raise ValueError("repeated candidate after local name and launch normalization")
        if tile:
            base=launch(t.part)
            if row["signature"]==signature(t.part["body"],base[-1],base[:3]):
                raise ValueError("repeated anchor: change the algorithm or launch")
        code=rewrite(t.anchor_src,t.dims[t.target],t.part["sha256"],proposal["body"],proposal["threads"],tile)
        row["applied_sha256"]=hashlib.sha256(code.encode()).hexdigest()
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
