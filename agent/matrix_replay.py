"""Separately evaluate originally rejected joint launch/body proposals. Never reissue a request."""
import argparse
from pathlib import Path

from agent.generation import read
from agent.matrix_sweep import bind,build,freeze,frozen,screen,source,PLAIN
from agent.source_scoring import bound,receipt
from optimization.matrix_actions import materialize
from optimization.matrix_branch import resolve,launch
from optimization.matrix_proposal import extract,compiler_error
from runner.device import verify_assigned_device


def run(feedback,out):
    folder=feedback/"L01"
    plan=read(folder/"plan.json")
    sweep=read(bound(plan["sweep"]))
    spec=read(bound(sweep["plan"]))
    t,entry=frozen(bound(spec["release"]),PLAIN)
    device=verify_assigned_device()
    if device!=plan["device"] or spec["old"]!=entry["final"]:
        raise ValueError("changed card or parent")
    key="L01"
    old=entry["final"]
    dims=t.dims[key]
    info=resolve(source(t,old),dims)
    bind(t,entry,device,bound(plan["sweep"]).parent)
    rows=[]
    for i in (1,3):
        path=folder/f"turn-{i}"/"turn.json"
        row=read(path)
        if (row["parent"]!=old or "candidate" in row or
                "new launch requires empty body" not in row["feedback"]["error"]):
            raise ValueError("not a rejected joint proposal")
        prop=row["proposal"]
        bound(row["response"])
        cfg=list(map(int,prop["launch"].split("x")))
        _,body=materialize(key,dims,cfg,extract(info["code"],prop["body"]),set())
        cid=build(t,old,{key:(cfg,body)})
        work=out/f"joint-{i}"
        work.mkdir(parents=True,exist_ok=True)
        freeze(work/"plan.json",dict(original=receipt(path),parent=old,candidate=cid,config=cfg,
                                     device=device,code=receipt(Path(__file__)),formal_performance_eligible=False))
        try:
            test=screen(t,work,cid,old,entry["expected"],[key])
        except RuntimeError:
            log=work/"test-1"/("compile-"+cid)/"process.log"
            if not log.exists() or b"Traceback" not in log.read_bytes():
                raise
            test=dict(error=compiler_error(log.read_text(errors="replace")),log=receipt(log))
        freeze(work/"result.json",test)
        rows.append(receipt(work/"result.json"))
        print(i,cfg,test.get("rows",test.get("error")),flush=True)
    freeze(out/"result.json",dict(trials=rows,formal_performance_eligible=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("feedback",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    run(args.feedback.resolve(),args.out.resolve())
