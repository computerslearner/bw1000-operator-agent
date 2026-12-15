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
from optimization.matrix_actions import materialize, fingerprint
from optimization.matrix_branch import launch, resolve
from optimization.matrix_exploration import (next_parent, feedback_view, structural,
                                             single_launch, normalize_zero, repair_hint)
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
每个分支的每个K块必须执行一次T.gemm(a,b,acc)，逐元素乘法缺少K归约且会越界。零写作T.Cast("float16",0)。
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


def run(release,out,arm,first=None):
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
           replay_first=receipt(first) if first else None,model_limit=2 if first else 3,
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
        origin = work
        if first and i==1:
            from analysis.body_audit import dispatch
            origin = first.parent
            dispatch(origin)
            old = read(first)
            original = read(origin.parent/"plan.json")
            if (origin.name!="turn-1" or original["release"]!=receipt(release)
                    or original["key"]!=key or original["arm"]!=arm or original["config"]!=receipt(CONFIG)
                    or any(old[k]!=row[k] for k in ("parent","fragment","parent_graph","config"))
                    or old.get("error")!="unknown TileLang intrinsic cast"):
                raise ValueError("expected original M04 cast failure")
            import json
            reply = read(bound(old["response"]))["choices"][0]["message"]["content"]
            if json.loads(reply)!=old["proposal"]:
                raise ValueError("changed original response")
        row["model_calls"] = int(origin==work)
        try:
            prop = request(work,payload,{},system=SYSTEM) if origin==work else old["proposal"]
            row["proposal"] = prop
            if prop["launch"]!="SOURCE":
                raise ValueError("source experiment requires SOURCE")
            raw = prop["body"]
            normalized = raw if isinstance(raw,str) and raw.lstrip().startswith("def ") else normalize_zero(raw)
            row["normalized_zero"] = "T.cast" in raw and "T.cast" not in normalized
            body = extract(info["code"],normalized)
            check_intent(prop["hypothesis"],info["body"],body)
            sig,body = materialize(key,dims,cfg,body,seen)
            row.update(signature=sig,structural=structural(info["body"],body,cfg))
            seen.add(sig)
            candidate = build(t,base,{key:(cfg,body)})
            row.update(candidate=candidate)
        except (ValueError,SyntaxError,TypeError,KeyError) as exc:
            if not (origin/"response.json").exists():
                raise
            message = str(exc)
            if message=="retain matrix multiply":
                message = "missing T.gemm(a,b,acc) inside each K loop. Elementwise a[u,v]*b[u,v] drops the K reduction."
            row.update(error=message[:250])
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
                if arm=="feedback" and row["structural"] and i<3:
                    ratio = row.get("observation",{}).get("kernel_speedup")
                    row["repair"] = repair_hint(body,detail,stats,ratio)
        row.update(request=receipt(origin/"request.json"),response=receipt(origin/"response.json"))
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
    cli.add_argument("--first",type=Path,help="Replay the original rejected cast before two new requests")
    args = cli.parse_args()
    run(args.release.resolve(),args.out.resolve(),args.arm,args.first.resolve() if args.first else None)
