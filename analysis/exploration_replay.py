"""Offline T01 audit. No model, compiler, device, or historical result writes."""
import argparse
import json
from pathlib import Path

from agent.generation import read
from agent.matrix_sweep import PLAIN, FUSED, frozen, source
from agent.source_scoring import bound, receipt
from analysis.body_audit import audit as audit_bodies, require
from analysis.matrix_feedback import audit as audit_matrices
from optimization.matrix_actions import materialize
from optimization.matrix_branch import launch, resolve
from optimization.matrix_proposal import check_intent, extract

RELEASE = "d4cda1bd8509cebf297a5dcaf712c97fe44cd52a0c4c8ecc1a4214ca5737d8fb"


def replay(root):
    feedback = root / "matrix-feedback"
    release = feedback / "frozen/release.json"
    require(receipt(release)["sha256"] == RELEASE, "wrong development release")
    rebuilt, rows = audit_matrices(root / "body-diagnostic/frozen/release.json", feedback)
    require(rebuilt == read(release), "release differs from independent reconstruction")
    decisions = []
    for row in rows:
        key = row["shape"]
        t, entry = frozen(release, FUSED if key == "L04" else PLAIN)
        require(t.g0 == entry["g0"], "wrong G0")
        for i in range(1, 4):
            work = feedback / key / f"turn-{i}"
            turn = read(work / "turn.json")
            prop = json.loads(read(bound(turn["response"]))["choices"][0]["message"]["content"])
            require(prop == turn["proposal"], "decision differs from original response")
            info = resolve(source(t, turn["parent"]), t.dims[key])
            item = dict(shape=key, round=i, parent=turn["parent"], g0=t.g0,
                        response=turn["response"]["sha256"], body=bool(prop["body"].strip()),
                        timed="vs_parent" in turn["feedback"])
            try:
                cfg = (launch(info) if prop["launch"] == "SOURCE"
                       else list(map(int, prop["launch"].split("x"))))
                body = extract(info["code"], prop["body"]) if item["body"] else info["body"]
                check_intent(prop["hypothesis"], info["body"], body)
                materialize(key, t.dims[key], cfg, body, set())
            except (ValueError, TypeError, SyntaxError) as exc:
                item["parser_error"] = str(exc)
            decisions.append(item)
    require(sum(r["timed"] for r in decisions) == sum(r["measured"] for r in rows) == 5,
            "unexpected timing count")
    joint = root / "matrix-joint"
    trials = read(joint / "result.json")["trials"]
    require(len(trials) == 2, "joint count")
    for i, ref in zip((1, 3), trials):
        work = joint / f"joint-{i}"
        require(bound(ref) == work / "result.json", "wrong joint trial")
        plan = read(work / "plan.json")
        original = feedback / "L01" / f"turn-{i}/turn.json"
        require(bound(plan["original"]) == original and
                plan["parent"] == read(original)["parent"], "wrong joint origin")
        result = read(bound(ref))
        bound(result["log"] if "error" in result else result["direct"]["report"])
    bodies = audit_bodies(root / "paired-schedules", root / "body-search/pci-0000_bf_00.0")
    require(bodies["direct"] == 13, "unexpected body timing count")
    return dict(release=RELEASE, decisions=decisions, bodies=bodies, joint=trials,
                parsed=sum("parser_error" not in r for r in decisions),
                model_calls=0, formal_performance_eligible=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    print(json.dumps(replay(cli.parse_args().results.resolve()), indent=2))
