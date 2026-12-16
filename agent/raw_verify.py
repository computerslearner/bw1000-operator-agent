"""Run unchanged historical G0 implementations through the existing isolated evaluator."""
import argparse
from pathlib import Path

from agent.exploration import context
from agent.generation import read
from agent.inherited_search import timing
from agent.matrix_sweep import freeze, source
from agent.source_scoring import bound, receipt
from runner.device import verify_assigned_device


def trial(root, name, plan):
    row = plan["starts"][name]
    cid = row["candidate"]
    t, _, registered, _ = context(bound(plan["release"]), row["key"])
    t.out = root / name
    (t.out / "admissions").mkdir(exist_ok=True, parents=True)
    t.g0 = cid
    t.parent = t.store.load(cid)
    t.base = read(bound(row["report"]))
    device = verify_assigned_device()
    if (t.base["device"] != device or t.base["source_candidate_id"] != cid
            or t.target != row["target"] or list(t.dims[t.target]) != row["dims"]
            or receipt(Path(t.base["source_path"]))["sha256"] != row["source_sha256"]
            or Path(t.base["source_path"]).read_bytes() != source(t, cid).encode()):
        raise ValueError("G0/PCI drift")
    t.pci = device["pci_bus_id"]
    t.state["spec"]["baseline"] = row["report"]
    t.state["candidates"] = {cid: dict(evaluation=row["report"])}
    return t, registered


def verify(root):
    plan = read(root / "audit.json")
    bound(plan["study"])
    freeze(root / "verification.json", dict(audit=receipt(root / "audit.json"),
           code=receipt(Path(__file__)), device=verify_assigned_device()))
    for name in dict.fromkeys(plan["panel"] + list(plan["starts"])):
        row = plan["starts"][name]
        t, _ = trial(root, name, plan)
        proof, report, graphs = t.measure(t.out, "unchanged", t.g0)
        if (report["status"] != "provisional_pass" or graphs != row["graphs"]
                or report["source_hash"] != row["source_sha256"]):
            raise ValueError("identity regression: " + name)
        freeze(t.out / "verified.json", dict(evaluation=proof, candidate=t.g0,
               checks=len(report["correctness"]["cases"]), graphs=graphs,
               torch=timing(report)[t.target], formal_performance_eligible=False))
        print(name, len(graphs), timing(report)[t.target], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    verify(cli.parse_args().root.resolve())
