"""Engineering three-turn experiment from a merged matrix release. Never writes to it."""
import argparse
import hashlib
from pathlib import Path

from agent.body_search import check, profile
from agent.generation import read
from agent.inherited_search import timing
from agent.matrix_agent import request, hardware
from agent.matrix_sweep import PLAIN, bind, build, freeze, frozen, screen, source
from agent.source_scoring import receipt, bound
from agent.v2_suite import CONFIG
from optimization.matrix_actions import materialize, fingerprint, strategy
from optimization.matrix_branch import launch, resolve
from optimization.matrix_exploration import next_parent, feedback_view, structural, single_launch
from optimization.matrix_proposal import extract, check_intent, compiler_error
from optimization.device_worker import CACHE
from runner.contract import ROOT
from runner.device import verify_assigned_device

SYSTEM = """在BW1000 gfx936上优化普通FP16矩阵乘。launch固定填SOURCE，必须写完整可替换的TileLang内层循环body。
保持FP16乘数与FP32 acc。框架已清零acc，算前512项，最后K由外部补上，不提交写回。只用ASCII，首行顶格。
禁止函数定义、导入、注释和省略号。允许T.serial(steps)、T.Pipelined(steps,num_stages=2)、T.Parallel、
T.alloc_fragment、T.alloc_shared、T.copy、T.min、T.if_then_else、T.gemm(a,b,acc)。用一句hypothesis给出假设及反证。
必须改变实际的数据访问或计算分工。主区整块读取，边缘必须合法。可考虑把A与B的边缘分开处理，或让相邻K块复用搬运。
已验证本配置共享内存到fragment的T.copy触发未声明matrix_load，改用显式索引。不可重复已试核体。
编译或数值错误时只修一次。若新源码随附了repair，优先直接修正其瓶颈。"""


def graph_details(t,cid,cfg):
    report = read(bound(t.state["candidates"][cid]["evaluation"]))
    pkg, = [p for p in CACHE.glob("*/"+cid+".json")
            if receipt(p)["sha256"] == report["device_packages"][cid]]
    dims = t.dims[t.target]
    case = read(pkg)["cases"]["x".join(map(str,dims))]
    return single_launch(case["graph"],dims,cfg)


def inspect_pair(t,work,opponent,candidate,graphs):
    records = []
    for label,cid in (("before",opponent),("after",candidate)):
        dest = work/label
        dest.mkdir(exist_ok=True)
        proof,obs = profile(t,dest,cid)
        records.append(dict(proof=proof,graph=graphs[cid][t.target],**obs))
    x,y = [p["kernel_median_us"] for p in records]
    return records, (x/y if x and y and min(x,y)>0 else None)


def run(release,out,arm):
    t,entry = frozen(release,PLAIN)
    key = t.target = "M04"
    dims = t.dims[key]
    base = entry["final"]
    cfg = launch(resolve(source(t,base),dims))
    if list(dims)!=[257,1025,513] or cfg!=[32,64,16,128]:
        raise ValueError("diagnostic requires the registered M04 loop and configuration")
    device = verify_assigned_device()
    out.mkdir(parents=True,exist_ok=True)
    frozen_files = ("agent/matrix_agent.py","agent/matrix_explore.py","agent/matrix_sweep.py",
                    "optimization/matrix_exploration.py","optimization/matrix_branch.py",
                    "optimization/matrix_actions.py","optimization/body_probes.py",
                    "optimization/body_edit.py","optimization/matrix_proposal.py")
    freeze(out/"plan.json",dict(device=device,arm=arm,release=receipt(release),base=base,
           g0=t.g0,rounds=3,profile_budget=2,config=receipt(CONFIG),key=key,
           code=[receipt(ROOT/p) for p in frozen_files],formal_performance_eligible=False))
    if (out/"result.json").exists():
        return
    bind(t,entry,device,out)
    graphs = {base:entry["expected"]}
    seen = {fingerprint(cfg,resolve(source(t,base),dims)["body"])}
    history = []
    for i in range(1,4):
        parent,leader = next_parent(base,history,arm)
        info = resolve(source(t,parent),dims)
        work = out/f"turn-{i}"
        work.mkdir(exist_ok=True)
        payload = dict(shape=key,dims=dims,round=i,config=cfg,editable=info["body"],
                       hardware=hardware(t,parent,key),attempts=feedback_view(history,arm))
        if arm!="blind":
            report = read(bound(t.state["candidates"][parent]["evaluation"]))
            payload["torch"] = timing(report)[key]
            if parent!=leader:
                payload["repair"] = history[-1]["repair"]
        row = dict(parent=parent,opponent=leader,parent_graph=graphs[parent][key],
                   fragment=hashlib.sha256(info["body"].encode()).hexdigest(),config=cfg,
                   source_author="model",config_author="fixed")
        try:
            prop = request(work,payload,{},system=SYSTEM)
            row["proposal"] = prop
            if prop["launch"]!="SOURCE":
                raise ValueError("source experiment requires SOURCE")
            body = extract(info["code"],prop["body"])
            check_intent(prop["hypothesis"],info["body"],body)
            sig,body = materialize(key,dims,cfg,body,seen)
            row.update(signature=sig,structural=structural(info["body"],body,cfg))
            seen.add(sig)
            candidate = build(t,base,{key:(cfg,body)})
            row.update(candidate=candidate)
        except (ValueError,SyntaxError,TypeError,KeyError) as exc:
            if not (work/"response.json").exists():
                raise
            row.update(error=str(exc)[:250])
        else:
            try:
                result = screen(t,work,candidate,leader,graphs[leader],[key])
            except RuntimeError:
                log = work/"test-1"/("compile-"+candidate)/"process.log"
                if not log.exists() or b"Traceback" not in log.read_bytes():
                    raise
                result = dict(error=compiler_error(log.read_text(errors="replace")),compile_log=receipt(log))
            row["test"] = result
            if "error" in result:
                row.update(error=result["error"])
            elif result["graphs"][key] in [g[key] for g in graphs.values()]:
                row.update(error="equivalent")
            else:
                detail = graph_details(t,candidate,cfg)
                graphs[candidate] = result["graphs"]
                stats = result["rows"][key]
                row.update(correct=True,graph=result["graphs"][key],stats=stats,launch=detail)
                if (arm!="blind" and i<3 and not any("profiles" in r for r in history)):
                    records,ratio = inspect_pair(t,work,leader,candidate,graphs)
                    row.update(profiles=records,observation=dict(kernel_speedup=ratio))
                if stats["vs_base"]<1.03 and row["structural"]:
                    mechanism = strategy(body)
                    if detail["lds"] and mechanism["shared"]:
                        row["repair"] = "已实际使用LDS。尝试只暂存一个复用的操作数，另一侧直接加载，检验能否减少搬运。"
                    elif not mechanism["interior_branch"]:
                        row["repair"] = "内区与边缘共用加载路径。保持当前访存设计，把条件移至K循环外，单独处理边缘。"
        row.update(request=receipt(work/"request.json"),response=receipt(work/"response.json"))
        history.append(row)
        _,winner = next_parent(base,history,arm)
        row["incumbent"] = winner
        freeze(work/"turn.json",row)
        print(i,parent[:10],row.get("error",row.get("stats")),winner[:10],flush=True)
    pairs = {}
    final = base
    if winner!=base:
        pairs["release"] = check(t,out/"vs-release",base,winner)
        if pairs["release"]["decision"]["shapes"][key]["status"]=="gain":
            final = winner
    freeze(out/"result.json",dict(plan=receipt(out/"plan.json"),history=history,
           screened=winner,final=final,pairs=pairs,formal_performance_eligible=False))
    print("engineering",final[:10],flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("release",type=Path)
    cli.add_argument("arm",choices=("feedback","blind","greedy"))
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    run(args.release.resolve(),args.out.resolve(),args.arm)
