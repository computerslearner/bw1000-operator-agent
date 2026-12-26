"""Build model proposals up to the first required device observation, without using a GPU."""
import argparse
from pathlib import Path

from agent.body_policy import CASES, context, policy_plan, propose
from agent.generation import read
from agent.source_scoring import receipt
from optimization.body_probes import preflight
from runner.contract import ROOT
from runner.process import save


def scope(prior, root, key, arm):
    t = context(prior,key,root/key)
    out = t.out/arm
    (out/"admissions").mkdir(parents=True,exist_ok=True)
    t.out = out
    spec = dict(**policy_plan(t),arm=arm,
                checks=[receipt(Path(__file__)),receipt(ROOT/"optimization/body_probes.py")])
    if (out/"plan.json").exists():
        if read(out/"plan.json")!=spec:
            raise ValueError("policy or inputs changed")
    else:
        save(out/"plan.json",spec)
    return t


def attempt(t,arm,prior,current,profile):
    work = t.out/f"turn-{len(prior)+1}"
    row = propose(t,arm,work,prior,current,profile)
    if row.get("candidate"):
        try:
            preflight(t.key,row["proposal"]["body"],row.get("tile"),t.dims[t.target])
        except ValueError as exc:
            row["error"] = str(exc)
            row["rejected"] = row.pop("candidate")
    path = work/"prepared.json"
    if path.exists() and read(path)!=row:
        raise ValueError("proposal drift")
    if not path.exists():
        save(path,row)
    return row


def prepare(t,arm):
    history = []
    for _ in range(3):
        row = attempt(t,arm,history,t.anchor,None)
        print(t.key,arm,row["turn"],row.get("error",row.get("candidate")),flush=True)
        if "candidate" in row:
            break
        history.append(row)


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prior",type=Path)
    cli.add_argument("root",type=Path)
    cli.add_argument("key",choices=list(CASES)+["all"])
    cli.add_argument("arm",choices=("feedback","blind"))
    return cli.parse_args()


if __name__=="__main__":
    args=arguments()
    for k in CASES if args.key=="all" else [args.key]:
        prepare(scope(args.prior,args.root,k,args.arm),args.arm)
