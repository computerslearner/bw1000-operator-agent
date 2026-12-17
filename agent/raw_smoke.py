"""Feasibility only. Three operators, two shapes, up to two real model requests each."""
import argparse
import ast
import json
import time
from pathlib import Path
from textwrap import indent

from agent.advisor import Advisor
from agent.body_acceptance import start
from agent.exploration import graph
from agent.generation import read
from agent.matrix_sweep import freeze, frozen, source
from agent.source_scoring import bound, receipt
from agent.study_search import apply
from agent.v2_suite import CONFIG, service
from optimization.device_worker import CACHE
from agent.schedule_search import fingerprints
from runner.device import verify_assigned_device

if __package__:
    from .raw_edit import validate
    from .raw_search import evaluate
else:
    from raw_edit import validate
    from raw_search import evaluate

CASES = (("matmul_v1", "tail-3", ("M03", "M04")),
         ("layernorm_compat_v1", "layer-2", ("M03", "L04")),
         ("reduce_sum_v1", None, ("M04", "L04")))
SEMANTICS = {
    "matmul_v1": 'A[M,K], B[K,N] FP16; FP32 dot accumulation; C[M,N] FP16.',
    "layernorm_compat_v1": 'X[M,N], Gamma[N], Beta[N] FP16; Y[M,N] FP16. FP32 mean, then centered squared deviation mean (biased variance), epsilon=1e-5, affine in FP32, round Y once.',
    "reduce_sum_v1": 'X[M,N] FP16; Y[M,1] FP32 = sum of row in FP32. Keep cancellation and long-row accuracy, every column included exactly once.'}
SYSTEM = '''你测试原始模型源码的硬件优化可行性。仅返回 hypothesis 和 body 的 JSON。
g0 是原始模块。只优化 target 的 dims，保持数值与调用契约。自行选择计算结构、并行分工或调度。
body 只写一个顶格 with T.Kernel(...) as (bx, by): 或 as bx: 及其内部代码。
不要写函数、import、注解、Markdown。外围定义 M,N（矩阵另有K）、输入及输出，见 semantics。
只用 T. 前缀的合法 API。可用 T.Kernel,T.ceildiv,T.Parallel,T.serial,T.Pipelined,T.alloc_fragment,T.alloc_shared,T.alloc_local,T.clear,T.fill,T.copy,T.gemm,T.Cast,T.float16,T.float32,T.reduce_sum,T.sqrt,T.rsqrt,T.sync_threads。
多维核写 as (bx, by): ，所有函数调用加 T. 前缀，大小写准确。T.gemm(A_shared,B_shared,acc) 放在 T.Parallel 外，FP32 acc 为二维 fragment。
T.reduce_sum(src,dst,dim=axis,clear=True) 使用 Buffer。不能把每线程局部标量误当整行归约。分片归约覆盖整行，正确处理非整除和近常量。
输出用 if 保护边界。常量分块直接写整数或在核内定义。不引用 G0 中的未定义局部变量。
有反馈时修复具体失败或根据完整调用及LDS调整。只返回一个候选，禁止外部库、修改输入或修改精度。'''


def render(raw, task, dims, body):
    if task == "matmul_v1":
        if __package__:
            from .raw_edit import render as matrix
        else:
            from raw_edit import render as matrix
        return matrix(raw, dims, False, body, gfx936_alias=True)
    code = validate(body)
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in (
                "X", "Y", "Gamma", "Beta"):
            raise ValueError("reserved row binding")
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and ast.unparse(node.value) in (
                "X", "Gamma", "Beta"):
            raise ValueError("input modification")
    if raw.count("def build(") != 1 or "_raw_parent" in raw or "_raw_target" in raw:
        raise ValueError("unsupported source")
    if task == "layernorm_compat_v1":
        signature = 'X: T.Tensor((M,N),"float16"), Gamma: T.Tensor((N,),"float16"), Beta: T.Tensor((N,),"float16"), Y: T.Tensor((M,N),"float16")'
    elif task == "reduce_sum_v1":
        signature = 'X: T.Tensor((M,N),"float16"), Y: T.Tensor((M,1),"float32")'
    else:
        raise ValueError("unregistered row task")
    result = raw.replace("def build(", "def _raw_parent(", 1).rstrip() + f'''

def build(*dims, block=256, threads=128):
    if dims != {tuple(dims)!r}:
        return _raw_parent(*dims, block=block, threads=threads)
    M, N = dims
    @T.prim_func
    def _raw_target({signature}):
{indent(code, '        ')}
    return tilelang.compile(_raw_target, target={{"kind":"hcu", "mcpu":"gfx936"}})
'''
    ast.parse(result)
    return result


def ask(folder, packet):
    schema = dict(type="object", properties={k: dict(type="string") for k in ("hypothesis", "body")},
                  required=["hypothesis", "body"], additionalProperties=False)
    advisor = Advisor(dict(read(CONFIG)["model"], max_tokens=3072, thinking_token_budget=384,
                           compact_vllm_json=True), system=SYSTEM, response_schema=schema)
    if (folder / "request.json").exists():
        state = read(folder / "request-state.json")
        if (state["status"] not in ("parsed", "invalid_response")
                or read(folder / "request.json") != advisor.request_data(packet)
                or any(receipt(folder / (k+".json"))["sha256"] != state[k+"_sha256"]
                       for k in ("request", "response"))):
            raise RuntimeError("unknown or changed dispatch")
        return advisor.parse_response((folder / "response.json").read_bytes(),
                                      (folder / "request.json").stat().st_size)[0]
    with service(CONFIG, str(folder)):
        return advisor.propose(packet, folder, 600)[0]


def run(root, audit):
    device = verify_assigned_device()
    root.mkdir(parents=True, exist_ok=True)
    freeze(root / "protocol.json", dict(kind="feasibility", audit=receipt(audit), device=device,
           cases=json.loads(json.dumps(CASES)), max_calls_per_shape=2, independent_confirmation=False,
           code=[receipt(Path(__file__).with_name(n)) for n in
                 ("raw_smoke.py", "raw_edit.py", "raw_search.py", "raw_verify.py")],
           formal_performance_eligible=False))
    spec = read(audit)
    for task, name, shapes in CASES:
        t, entry = frozen(bound(spec["release"]), task)
        t.g0 = spec["starts"][name]["candidate"] if name else entry["g0"]
        t.parent = t.store.load(t.g0)
        if name:
            t.base = read(bound(spec["starts"][name]["report"]))
        t.pci = device["pci_bus_id"]
        t.out = root / task
        (t.out / "admissions").mkdir(parents=True, exist_ok=True)
        t.state["started"] = time.time()
        t.state["spec"]["limits"]["wall"] = 7200
        start(t, device, t.out / "reference")
        report = t.state["candidates"][t.g0]["evaluation"]
        freeze(t.out / "g0.json", dict(candidate=t.g0, evaluation=report,
                                       source_sha256=t.base["source_hash"]))
        pkg, = [p for p in CACHE.glob("*/"+t.g0+".json") if receipt(p)["sha256"] == t.base["device_packages"][t.g0]]
        original = fingerprints(read(pkg)["cases"], t.dims)
        raw = source(t, t.g0)
        for shape in shapes:
            t.target = shape
            case = t.out / shape
            case.mkdir(exist_ok=True)
            if (case / "result.json").exists():
                continue
            history = []
            graphs = {t.g0: original}
            for turn in (1, 2):
                folder = case / str(turn)
                folder.mkdir(exist_ok=True)
                packet = dict(g0=raw, target=shape, dims=t.dims[shape], semantics=SEMANTICS[task],
                              hardware=dict(target="gfx936", wave=64, cu=80, lds_limit=65536),
                              baseline_launch=graph(t, t.g0, original[shape]), attempts=history)
                if (folder / "turn.json").exists():
                    row = read(folder / "turn.json")
                    if "evaluation" in row and read(bound(row["evaluation"]))["status"] == "provisional_pass":
                        t.state["candidates"][row["candidate"]] = dict(evaluation=row["evaluation"])
                    if row["phase"] == "timed":
                        graphs[row["candidate"]] = original | {shape: row["graph"]}
                else:
                    row = dict(phase="parse")
                    try:
                        proposal = ask(folder, packet)
                        if not isinstance(proposal, dict) or set(proposal) != {"hypothesis", "body"}:
                            raise ValueError("invalid schema")
                        row.update(proposal)
                        text = render(raw, task, t.dims[shape], row["body"])
                        cid = apply(t, t.g0, raw, text)
                    except (ValueError, SyntaxError) as error:
                        row["error"] = str(error)[:260]
                    else:
                        row.update(evaluate(t, folder, cid, graphs, history))
                    freeze(folder / "turn.json", row)
                history.append(row)
                print(task, shape, turn, row["phase"], row.get("metrics"), row.get("error"), flush=True)
                if row["phase"] == "timed" and row["metrics"]["wall_vs_g0"] >= 1.03 and row["iqr"] <= .1:
                    break
            freeze(case / "result.json", dict(g0=t.g0, baseline=report, target=shape,
                   dims=t.dims[shape], turns=history, feasibility_only=True,
                   formal_performance_eligible=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("audit", type=Path)
    args = cli.parse_args()
    run(args.root.resolve(), args.audit.resolve())
