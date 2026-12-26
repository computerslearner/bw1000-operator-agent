"""Development screen only. Rebuild the delivery baseline before each three-round trial."""
import argparse
from pathlib import Path

from agent.body_acceptance import start
from agent.body_policy import CASES, context, policy_plan
from agent.body_search import search
from agent.generation import read
from agent.inherited_search import timing, verify
from agent.source_scoring import bound, receipt
from runner.contract import ROOT
from runner.device import verify_assigned_device
from runner.process import save


def diagnose(release, out, key, arm):
    task, shape = CASES[key]
    device = verify_assigned_device()
    if device["name"]!="BW1000_H":
        raise ValueError("unexpected device")
    entry = read(release)["tasks"][task]
    prior = bound(entry["prior"])
    folder = out/key/arm
    t = context(prior.parents[2],key,folder)
    t.pci = device["pci_bus_id"]
    t.delivery, t.delivery_graphs = entry["final"], entry["expected"]
    if t.g0!=entry["g0"] or t.store.load(t.delivery).manifest_sha256!=entry["manifest"]:
        raise ValueError("delivery changed")
    t.seed_row = None
    if shape in entry["changes"]:
        seed = read(bound(entry["changes"][shape]))
        if seed["graphs"][shape]!=entry["expected"][shape]:
            raise ValueError("unverified delivery seed")
        t.seed_row = next(r for r in seed["history"] if r.get("candidate")==seed["final"])
    elif key!="layer" and t.priors["feedback"]["graph"]!=entry["expected"][shape]:
        raise ValueError("unmatched anchor")
    (folder/"admissions").mkdir(parents=True,exist_ok=True)
    spec = dict(**policy_plan(t), device=device, arm=arm, release=receipt(release),
                delivery=t.delivery, checks=[receipt(p) for p in (Path(__file__),ROOT/"agent/body_prepare.py",
                    ROOT/"optimization/body_probes.py",ROOT/"analysis/body_replay.py",ROOT/"agent/body_search.py",
                    ROOT/"agent/model_backends.py")])
    plan = folder/"plan.json"
    if plan.exists() and read(plan)!=spec:
        raise ValueError("changed trial")
    if not plan.exists():
        save(plan,spec)
    if (folder/"diagnostic.json").exists():
        return
    refs = out/"references"/t.pci.replace(":","_")/task
    refs.mkdir(parents=True,exist_ok=True)
    start(t,device,refs)
    _, parent = verify(t,refs,t.delivery,t.delivery_graphs,"delivery")
    t.initial_speedup=timing(parent)[shape]
    print(key,arm,"delivery",t.pci,t.initial_speedup,flush=True)
    search(t,arm,diagnostic=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("release",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("key",choices=list(CASES)+["all"])
    cli.add_argument("arm",choices=["feedback","blind","both"])
    args=cli.parse_args()
    for i,case in enumerate(CASES if args.key=="all" else [args.key]):
        arms = ["feedback","blind"] if i%2==0 else ["blind","feedback"]
        for arm in arms if args.arm=="both" else [args.arm]:
            diagnose(args.release.resolve(),args.out.resolve(),case,arm)
