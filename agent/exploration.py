"""Bounded BW1000 development search. Default command only checks frozen source on CPU."""
import argparse
import difflib
import hashlib
import json
import math
from pathlib import Path

from agent.body_search import check, profile
from agent.generation import read
from agent.inherited_search import checked_pair, timing
from agent.matrix_agent import request
from agent.matrix_sweep import bind, freeze, frozen, source
from agent.source_scoring import bound, receipt
from agent.v2_suite import CONFIG
from analysis.body_audit import dispatch
from optimization.candidates import encode_unified_diff
from optimization.device_worker import CACHE
from optimization.exploration_policy import (TARGETS, DEVELOPMENT, TAIL, FUSED, initial,
    actions, check_launch, plan_edit, render, view)
from optimization.matrix_exploration import next_parent, repair_hint
from optimization.matrix_proposal import compiler_error
from runner.contract import ROOT
from runner.device import verify_assigned_device

COMMON = """BW1000 gfx936。只提交hypothesis、launch、body。一次改一个机制，假设需包含反证。
SOURCE提交完整editable替换，首行顶格，ASCII，无函数、导入、注释和省略号。不能只改变量名。
若scope=interior，仅提交主区K循环，保留流水，A和B都用连续切片T.copy，其余代码由框架保留。
MAIN只改主区。THREADS、TILE、BK由控制器确定配置，可给出配套代码或留空。GROUP只调块序，body留空。
第一轮优先改变加载或计算分工。若实测或编译失败，针对原因修正，禁止重复提交原循环。"""
MATRIX = """每条路径仅一个遍历steps的K循环，每次直接执行T.gemm(a,b,acc)。禁止逐元素乘法替代归约。
acc已清零，FP32累加，写回由框架完成。允许T.serial、T.Pipelined、T.Parallel、T.copy、T.alloc_fragment、
T.alloc_shared、T.min、T.if_then_else和T.Cast。共享到片段的T.copy曾触发matrix_load错误，可改用显式索引。"""
LAYER = """LayerNorm整行。只提交行内计算。X[row,j]、Gamma[j]、Beta[j]为FP16，N为整行长度。
FP32归约，方差用居中值平方的均值，epsilon=1e-5。结果舍入至FP16写Y[row,j]。比较缓存和重读。
禁止用已平方数据作为分子。交替正负输入应保留符号。使用T.Parallel(N)、T.reduce_sum、T.rsqrt。"""


def prompt(key):
    if key=="layer":
        return COMMON+LAYER
    dtype = ("输入FP16，乘数显式转成FP32，C和加偏置后各舍入一次，SiLU写回受保护。"
             if key in FUSED else "乘数为FP16。")
    boundary = ("尾K由框架补齐，边缘先加lane再截断，不能少算最后一个完整块。"
                if key in TAIL else "完整块。可用GROUP改变相邻块顺序，或改变操作数复用方式。")
    return COMMON+MATRIX+dtype+boundary


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def context(release,key):
    task,target = TARGETS[key]
    t,entry = frozen(release,task)
    t.target = target
    src = source(t,entry["final"])
    dims = t.dims[target]
    return t,entry,src,initial(key,src,dims)


def graph(t,cid,expected):
    report = read(bound(t.state["candidates"][cid]["evaluation"]))
    if report["source_candidate_id"]!=cid or report["device"]!=t.base["device"] or report["inputs"]!=t.base["inputs"]:
        raise ValueError("wrong graph binding")
    pkg, = [p for p in CACHE.glob("*/"+cid+".json")
            if receipt(p)["sha256"]==report["device_packages"][cid]]
    case = read(pkg)["cases"]["x".join(map(str,t.dims[t.target]))]
    if hashlib.sha256(json.dumps(case,sort_keys=True).encode()).hexdigest()!=expected:
        raise ValueError("graph identity mismatch")
    return case["graph"]


def validate_profile(meta,facts,baseline,device,cid,key,dims):
    if (meta["baseline_sha256"]!=baseline["sha256"] or facts["shape_id"]!=key
            or meta["shape_id"]!=key or facts["shape"]!=list(dims) or facts["device"]!=device
            or facts["source_candidate_id"]!=cid or not facts["input_sha256"]
            or facts["input_sha256"]!=meta["worker"]["input_sha256"]):
        raise ValueError("profile is not bound to this trial")
    values = {o["name"]:o["value"] for o in facts["observations"]}
    value = values.get("kernel_median_us")
    return value if isinstance(value,(int,float)) and math.isfinite(value) and value>0 else None


def profiles(t,work,ids,graphs):
    pair = []
    for name,cid in zip(("before","after"),ids):
        path = work/name
        path.mkdir(exist_ok=True)
        proof,_ = profile(t,path,cid)
        meta = read(bound(proof))
        facts = read(bound(meta["analysis"]["feedback"]))
        baseline = t.state["candidates"][cid]["evaluation"]
        if read(bound(baseline))["device_packages"]!=meta["device_packages"]:
            raise ValueError("profile package mismatch")
        value = validate_profile(meta,facts,baseline,t.base["device"],cid,t.target,t.dims[t.target])
        pair.append(dict(candidate=cid,proof=proof,input=facts["input_sha256"],kernel_us=value,
                         graph=graphs[cid][t.target]))
    if pair[0]["input"]!=pair[1]["input"]:
        raise ValueError("unequal profile inputs")
    a,b = [p["kernel_us"] for p in pair]
    return pair, a/b if a and b else None


def measure(t,key,work,row,program,graphs):
    cid,opponent = row["candidate"],row["opponent"]
    target = t.target
    row.update(compilations=1)
    try:
        proof,data,actual = t.measure(work,"test",cid)
    except RuntimeError:
        log = work/"test-1"/("compile-"+cid)/"process.log"
        if not log.is_file() or b"Traceback" not in log.read_bytes():
            raise
        row.update(phase="compile",error=compiler_error(log.read_text(errors="replace")),log=receipt(log))
        return
    row["evaluation"] = proof
    if data["status"]!="provisional_pass":
        row.update(phase="correctness",error="full correctness failed")
        return
    if any(actual[q]!=graphs[opponent][q] for q in t.dims if q!=target):
        raise ValueError("non-target graph changed")
    if any(g[target]==actual[target] for g in graphs.values()):
        row.update(phase="duplicate",error="equivalent graph")
        return
    detail = check_launch(key,t.dims[target],program,graph(t,cid,actual[target]))
    pair = checked_pair(t,work,"challenge",opponent,cid)
    values = pair["summary"]["shapes"][target]
    row.update(phase="timed",correct=True,graph=actual[target],launch=detail,
               challenges=1,direct=pair["report"],stats=dict(torch=timing(data)[target],
               vs_base=values["speedup"],iqr=max(values[s]["relative_iqr"] for s in ("candidate","reference"))))
    graphs[cid] = actual


def validate_checkpoint(row,context_id,work):
    if row["context"]!=context_id:
        raise ValueError("resume context changed")
    dispatch(work)
    for name in ("request","response"):
        if bound(row[name])!=work/(name+".json"):
            raise ValueError("request belongs to another turn")
    for name in ("evaluation","direct","log"):
        if name in row:
            bound(row[name])
    for rec in row.get("profiles",[]):
        bound(rec["proof"])


def run(release,key,arm,out,*,scoped=False):
    t,entry,src,root = context(release,key)
    base = entry["final"]
    dims = t.dims[t.target]
    device = verify_assigned_device()
    out.mkdir(parents=True,exist_ok=True)
    files = ("agent/exploration.py","optimization/exploration_policy.py","optimization/matrix_exploration.py",
             "optimization/matrix_actions.py","optimization/matrix_branch.py","optimization/matrix_proposal.py",
             "optimization/body_edit.py","optimization/body_probes.py","agent/matrix_agent.py",
             "agent/body_search.py","agent/matrix_sweep.py","agent/model_backends.py","analysis/body_replay.py")
    if scoped:
        files += ("agent/scoped_proposal.py",)
    freeze(out/"plan.json",dict(key=key,task=t.task,shape=t.target,arm=arm,base=base,g0=t.g0,
           release=receipt(release),model=receipt(CONFIG),device=device,code=[receipt(ROOT/f) for f in files],
           rounds=3,profiles=2,formal_performance_eligible=False))
    plan = receipt(out/"plan.json")
    if (out/"result.json").exists():
        saved = read(out/"result.json")
        if saved["plan"]!=plan or len(saved["turns"])!=3:
            raise ValueError("invalid completed result")
        past = []
        for i,ref in enumerate(saved["turns"],1):
            work = out/f"turn-{i}"
            if bound(ref)!=work/"turn.json":
                raise ValueError("wrong completed turn")
            row = read(bound(ref))
            validate_checkpoint(row,row["context"],work)
            if next_parent(base,past,arm)!=(row["parent"],row["opponent"]):
                raise ValueError("wrong completed lineage")
            past.append(row)
        if next_parent(base,past,arm)[1]!=saved["screened"]:
            raise ValueError("wrong completed winner")
        return saved
    bind(t,entry,device,out)
    programs,graphs = {base:root},{base:entry["expected"]}
    history,turns,seen = [],[],{root.identity}
    for i in range(1,4):
        parent,leader = next_parent(base,history,arm)
        program = programs[parent]
        repair = history[-1].get("repair") if parent!=leader and arm=="feedback" else None
        payload = view(key,dims,program,history,arm,seen,repair)
        payload["hardware"] = dict(arch="gfx936",wave=64,cu=80,lds_limit=65536,
              actual=check_launch(key,dims,program,graph(t,parent,graphs[parent][t.target])))
        if arm!="blind" and not history:
            payload["starting_vs_torch"] = timing(read(bound(t.state["candidates"][base]["evaluation"])))[t.target]
        work = out/f"turn-{i}"
        work.mkdir(exist_ok=True)
        context_id = digest([plan,turns,parent,leader,program.identity,payload])
        path = work/"turn.json"
        if path.exists():
            row = read(path)
            validate_checkpoint(row,context_id,work)
            if "signature" in row:
                seen.add(row["signature"])
            if row["phase"]=="timed":
                cid = row["candidate"]
                candidate,meta = plan_edit(key,dims,program,row["edit"],seen-{row["signature"]},
                                           main_only=payload["scope"]=="interior")
                if meta["signature"]!=row["signature"] or row["parent"]!=parent or row["opponent"]!=leader:
                    raise ValueError("wrong resumed program")
                programs[cid] = candidate
                graphs[cid] = entry["expected"] | {t.target:row["graph"]}
                t.state["candidates"][cid] = dict(evaluation=row["evaluation"])
                graph(t,cid,row["graph"])
        else:
            row = dict(context=context_id,parent=parent,opponent=leader,parent_graph=graphs[parent][t.target],
                       phase="parse",model_calls=1,compilations=0,challenges=0,scope=payload["scope"])
            choices = [a for a in payload["available"] if a!="SOURCE"]
            try:
                if scoped:
                    from agent.scoped_proposal import ask
                    proposal = ask(work,key,payload,program)
                else:
                    proposal = request(work,payload,choices,system=prompt(key))
                if (not isinstance(proposal,dict) or set(proposal)!={"launch","hypothesis","body"}
                        or not all(isinstance(v,str) for v in proposal.values())):
                    raise ValueError("malformed proposal")
                row["proposal"] = proposal
                if proposal["launch"] not in payload["available"] and not (
                        scoped and key in TAIL and proposal["launch"]=="MAIN"):
                    raise ValueError("action unavailable")
                focus = payload["scope"]=="interior"
                edit = proposal | {"launch":"MAIN"} if focus else proposal
                row["edit"] = edit
                candidate,meta = plan_edit(key,dims,program,edit,seen,main_only=focus)
                if not history and not meta["structural"]:
                    raise ValueError("first proposal must change data flow or work partition")
                merged = render(key,src,dims,candidate)
                diff = difflib.unified_diff(src.splitlines(True),merged.splitlines(True),
                         fromfile="a/generated.py",tofile="b/generated.py")
                patch = encode_unified_diff(diff)
            except (ValueError,SyntaxError,TypeError,KeyError) as exc:
                if not (work/"response.json").exists():
                    raise
                message = str(exc)[:250]
                row.update(error=message,phase="duplicate" if message.startswith(("equivalent","repeated")) else "parse")
            else:
                row.update(meta)
                seen.add(candidate.identity)
                cid = t.store.apply(t.task,base,patch,shape_spec=t.base["shape_spec"]).id
                row["candidate"] = cid
                measure(t,key,work,row,candidate,graphs)
                if row["phase"]=="timed":
                    programs[cid] = candidate
                    ratio = None
                    if arm!="blind" and i<3 and not any("profiles" in h for h in history):
                        pair,ratio = profiles(t,work,[leader,cid],graphs)
                        row.update(profiles=pair,observation=dict(kernel_speedup=ratio))
                    if arm=="feedback" and i<3 and row["structural"] and key!="layer":
                        row["repair"] = repair_hint(candidate.body,row["launch"],row["stats"],ratio)
            dispatch(work)
            row.update(request=receipt(work/"request.json"),response=receipt(work/"response.json"))
            freeze(path,row)
        history.append(row)
        turns.append(receipt(path))
    _,winner = next_parent(base,history,arm)
    result = dict(plan=plan,turns=turns,screened=winner,final=base,formal_performance_eligible=False)
    if winner!=base:
        comparison = check(t,out/"independent",base,winner)
        result["comparison"] = comparison
        if comparison["decision"]["shapes"][t.target]["status"]=="gain":
            result["final"] = winner
    freeze(out/"result.json",result)
    return result


def prepare(release):
    for key in TARGETS:
        t,entry,src,parent = context(release,key)
        dims = t.dims[t.target]
        choices = actions(key,dims,parent,{parent.identity})
        count = 0
        for axis in choices:
            if axis=="MAIN":
                continue
            edit = dict(launch=axis,body="",hypothesis="offline validation")
            child,_ = plan_edit(key,dims,parent,edit,{parent.identity})
            render(key,src,dims,child)
            check_launch(key,dims,parent,graph_from_cache(t,entry))
            count += 1
        if not count:
            raise ValueError("no valid mappings")
        print(key,entry["final"][:12],count,sorted(choices))


def graph_from_cache(t,entry):
    from agent.schedule_search import fingerprints
    for path in CACHE.glob("*/"+entry["final"]+".json"):
        cases = read(path)["cases"]
        if fingerprints(cases,t.dims)==entry["expected"]:
            return cases["x".join(map(str,t.dims[t.target]))]["graph"]
    raise ValueError("frozen package unavailable")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("release",type=Path)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--target",choices=list(TARGETS)+["development"])
    cli.add_argument("--arm",choices=["feedback","blind","greedy"])
    cli.add_argument("--scoped",action="store_true")
    args = cli.parse_args()
    release = args.release.resolve()
    if not args.target and not args.out and not args.arm:
        prepare(release)
    elif args.out and args.target=="development" and not args.arm:
        for i,key in enumerate(DEVELOPMENT):
            for arm in (("blind","feedback") if i%2==0 else ("feedback","blind")):
                run(release,key,arm,args.out.resolve()/key/arm,scoped=args.scoped)
    elif args.out and args.arm and args.target in TARGETS:
        run(release,args.target,args.arm,args.out.resolve(),scoped=args.scoped)
    else:
        cli.error("give release alone for offline preflight, or --target and --out plus --arm for individual runs")
