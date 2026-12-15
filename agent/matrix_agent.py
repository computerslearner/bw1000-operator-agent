"""Three feedback rounds per matrix target. No generated Python executes on the host."""
import argparse
import hashlib
from pathlib import Path
from agent.advisor import Advisor
from agent.generation import read
from agent.body_search import check
from agent.inherited_search import timing, verify, pt_pass
from agent.matrix_sweep import bind, build, freeze, frozen, screen, source, PLAIN, FUSED
from agent.source_scoring import bound, receipt
from agent.v2_suite import CONFIG, service, final_rows
from optimization.matrix_branch import resolve, launch
from optimization.matrix_actions import fingerprint, options, materialize, strategy
from optimization.matrix_proposal import extract, check_intent, compiler_error
from optimization.device_worker import CACHE
from runner.contract import ROOT
from runner.device import verify_assigned_device

SYSTEM="""BW1000 gfx936 多轮 TileLang 源码优化。每次一个实验。根据实测失败及时换方向。
先写 launch。必须从 available 选择。body 留空仅改变分块，写入循环则联合改变配置与实现。
选择 SOURCE 则保留当前 launch，body 必须给出完整替换的 K 循环及加载与 T.gemm，ASCII，首行顶格。只改循环优先选 SOURCE。
禁止修改输入、主机调用、import、注释或省略号。只允许 T.gemm(a,b,acc) 三个位置参数，禁止 dtype 关键字。
可用 T.serial(steps) 或 T.Pipelined(steps,num_stages=2)，T.copy，T.Parallel，T.Cast，T.alloc_fragment，T.alloc_shared。
acc 已清零，写回与舍入不可改。之前失败过的同一加载与分块组合不可重试。优先利用当前最快代码。
hypothesis 用一句话说明改动与可检验的预期。目标超过当前版本且完整调用相对 PyTorch >1.5。"""
GUIDE={
 "M04":"FP16 乘数。只算前512项，末K由框架补上。边界先加lane再截断。保持32x64方向，可尝试两级流水与共享加载，或减少冗余掩码和分支。",
 "L01":"FP16 乘数。64个输出块不足80CU，但128线程缩块可能退化。优先探索256线程的BK32和BK16，或共享加载。",
 "L04":"FP32 乘数。FP16暂存必须显式转FP32。已知原128x128x16的双级流水退化，不重复。可改变BK提高复用，注意LDS。"
}


def request(folder,payload,choices,*,system=SYSTEM):
    props=dict(launch=dict(type="string",enum=["SOURCE",*choices]),body=dict(type="string"),
               hypothesis=dict(type="string"))
    schema=dict(type="object",properties=props,required=list(props),additionalProperties=False)
    advisor=Advisor(dict(read(CONFIG)["model"],max_tokens=2300,thinking_token_budget=512,compact_vllm_json=True),
                    system=system,response_schema=schema)
    req=folder/"request.json"
    if req.exists():
        state=read(folder/"request-state.json")
        if (state["status"] not in ("parsed","invalid_response") or read(req)!=advisor.request_data(payload)
                or any(receipt(folder/(k+".json"))["sha256"]!=state[k+"_sha256"] for k in ("request","response"))):
            raise RuntimeError("changed or unresolved dispatch")
        return advisor.parse_response((folder/"response.json").read_bytes(),req.stat().st_size)[0]
    with service(CONFIG,str(folder)):
        return advisor.propose(payload,folder,600)[0]


def hardware(t,cid,key):
    report=read(bound(t.state["candidates"][cid]["evaluation"]))
    pkg,=[p for p in CACHE.glob("*/"+cid+".json") if receipt(p)["sha256"]==report["device_packages"][cid]]
    case=read(pkg)["cases"]["x".join(map(str,t.dims[key]))]
    calls=case["graph"]["calls"]
    return dict(pci=t.pci,arch="gfx936",cu=80,wave=64,lds_limit=65536,
                actual_grid=[c["grid"] for c in calls],block=[c["block"] for c in calls])


def run(release,sweep,out,task,key):
    t,entry=frozen(release,task)
    base=entry["final"]
    device=verify_assigned_device()
    origin=receipt(sweep/task/"result.json")
    records=read(bound(origin))
    spec=read(bound(records["plan"]))
    if (spec["release"]!=receipt(release) or spec["device"]!=device or spec["old"]!=base):
        raise ValueError("sweep and feedback must share physical card and release")
    folder=out/key
    folder.mkdir(parents=True,exist_ok=True)
    freeze(folder/"plan.json",dict(task=task,target=key,sweep=origin,device=device,rounds=3,
           code=[receipt(ROOT/p) for p in ["agent/matrix_agent.py","optimization/matrix_actions.py",
                   "optimization/matrix_branch.py","agent/matrix_sweep.py","optimization/body_edit.py",
                   "optimization/body_probes.py","agent/model_backends.py","optimization/matrix_proposal.py"]],model=receipt(CONFIG),
           formal_performance_eligible=False))
    if (folder/"result.json").exists():
        return
    parent,data=bind(t,entry,device,sweep/task)
    if parent!=records["parent"]:
        raise ValueError("wrong parent report")
    t.target=key
    dims=t.dims[key]
    info=resolve(source(t,base),dims)
    original=launch(info)
    current=base
    expected=entry["expected"]
    seen={fingerprint(original,info["body"])}
    tried=[dict(config=original,torch=timing(data)[key],origin="release")]
    graphs={expected[key]}
    best=1.03
    seed_cfg=None
    for row in records["history"]:
        cfg=row["config"][key]
        seen.add(fingerprint(cfg,info["body"]))
        if key not in row.get("rows",{}):
            tried.append(dict(config=cfg,error=row.get("error","same graph")))
            continue
        graphs.add(row["graphs"][key])
        r=row["rows"][key]
        tried.append(dict(config=cfg,torch=r["torch"],vs_release=r["vs_base"]))
        if r["vs_base"]>best and r["iqr"]<=.10:
            best=r["vs_base"]
            seed_cfg=cfg
            expected=entry["expected"] | {key:row["graphs"][key]}
    if seed_cfg:
        current=build(t,base,{key:(seed_cfg,None)})
        _,data=verify(t,folder,current,expected,"seed")
    seed=current
    seed_graphs=expected
    history=[]
    print(key,"seed",current[:10],timing(data)[key],flush=True)
    for n in range(1,4):
        work=folder/f"turn-{n}"
        work.mkdir(exist_ok=True)
        info=resolve(source(t,current),dims)
        cfg=launch(info)
        choices=options(key,cfg,info["body"],seen)
        payload=dict(shape=key,dims=dims,round=n,current=current,current_config=cfg,
                     editable=info["body"],torch=timing(data)[key],hardware=hardware(t,current,key),
                     hint=GUIDE[key],attempts=tried,available=["SOURCE",*choices])
        row=dict(parent=current,graph=expected[key],fragment=hashlib.sha256(info["body"].encode()).hexdigest())
        note={}
        try:
            prop=request(work,payload,choices)
            row["proposal"]=prop
            opt=prop["launch"]
            if opt!="SOURCE" and opt not in choices:
                raise ValueError("unknown launch")
            config=cfg if opt=="SOURCE" else choices[opt][0]
            body=extract(info["code"],prop["body"]) if prop["body"].strip() or opt=="SOURCE" else info["body"]
            check_intent(prop["hypothesis"],info["body"],body)
            sig,body=materialize(key,dims,config,body,seen)
            seen.add(sig)
            note.update(config=config,mechanism=strategy(body),action=opt,
                        edited=fingerprint(config,info["body"])!=sig)
            candidate=build(t,base,{key:(config,body)})
            row.update(candidate=candidate,signature=sig)
        except (ValueError,SyntaxError,TypeError) as exc:
            if not (work/"response.json").exists():
                raise
            note["error"]=str(exc)[:250]
        else:
            try:
                test=screen(t,work,candidate,current,expected,[key])
            except RuntimeError:
                log=work/"test-1"/("compile-"+candidate)/"process.log"
                if not log.exists() or b"Traceback" not in log.read_bytes():
                    raise
                test=dict(error=compiler_error(log.read_text(errors="replace")),compile_log=receipt(log))
            row["test"]=test
            if "error" in test:
                note["error"]=test["error"]
            elif test["graphs"][key] in graphs:
                note["error"]="equivalent previously measured graph"
            else:
                graphs.add(test["graphs"][key])
                stats=test["rows"][key]
                note.update(torch=stats["torch"],vs_parent=stats["vs_base"])
                if stats["vs_base"]>=1.03 and stats["iqr"]<=.10:
                    current,expected=candidate,test["graphs"]
                    data=read(bound(test["evaluation"]))
        tried.append(note)
        row.update(incumbent=current,feedback=note,request=receipt(work/"request.json"),
                   response=receipt(work/"response.json"))
        history.append(row)
        freeze(work/"turn.json",row)
        print(key,n,note,flush=True)
    freeze(folder/"screened.json",dict(plan=receipt(folder/"plan.json"),history=history,
           seed=seed,screened=current,expected=expected))
    pairs={}
    final=current
    if current!=seed and seed!=base:
        pairs["seed"]=check(t,folder/"vs-seed",seed,current)
        if pairs["seed"]["decision"]["shapes"][key]["status"]!="gain":
            final=seed
    if final!=base:
        pairs["release"]=check(t,folder/"vs-release",base,final)
        if pairs["release"]["decision"]["shapes"][key]["status"]!="gain":
            final=base
    if final==base:
        expected=entry["expected"]
    elif final==seed:
        expected=seed_graphs
    checks=[verify(t,folder,final,expected,f"final-{i}") for i in range(3)]
    row=final_rows([r for _,r in checks],list(t.dims),None)[key]
    freeze(folder/"result.json",dict(screened=receipt(folder/"screened.json"),final=final,
           graphs=expected,checks=[p for p,_ in checks],pairs=pairs,stats=row,pt_pass=pt_pass(row),
           formal_performance_eligible=False))
    print(key,"final",final[:10],row["pytorch"],pt_pass(row),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ("release","sweep","out"):
        cli.add_argument(field,type=Path)
    cli.add_argument("keys",nargs="+",choices=list(GUIDE))
    args=cli.parse_args()
    for key in args.keys:
        run(args.release.resolve(),args.sweep.resolve(),args.out.resolve(),FUSED if key=="L04" else PLAIN,key)
