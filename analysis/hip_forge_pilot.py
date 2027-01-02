"""Read-only, paired Step 1 summaries. Only open named members of one deployment."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from agent.hip_forge_generation import digest
from agent.hip_forge_protocol import cohort, stem
from agent.hip_forge_runtime import read, require, sha
from analysis.hip_forge_evidence import call_times, device
from analysis.hip_forge_panel import ratio, shape_metrics


def unfinished(folder, card):
    marker = folder.parents[2]/"temp"/("interruption-"+folder.name+".json")
    if marker.is_file():
        row = read(marker)
        require(row["status"] == "operator_aborted" and row["worker_stopped"] is True
                and row["card"] == card and row["path"] == str(folder)
                and row["formal_performance_eligible"] is False, "unbound interruption")
        return dict(source=sha(marker),**{k:row[k] for k in ("status","reason","settled","requests")})
    return {"status":"budget_stop" if (folder/"budget-stop.json").is_file() else "missing"}


def outcome(initial, *, blocked=None):
    if initial is None:
        return "missing"
    stop = initial.get("stop", "")
    if stop.startswith("budget:") or (stop == "no_eligible_group" and blocked
                                      and set(blocked.values()) == {"budget"}):
        return "budget_stop"
    if stop == "model_failure" or not initial.get("release", False):
        return "failed"
    return "passed"


def check_usage(rows, used):
    require(not used["unknown_usage"] and used["requests"] == len(rows), "unaccounted request")
    for r in rows:
        if r["reasoning_tokens"] is not None:
            require(r["completion_tokens"] == r["reasoning_tokens"] + r["content_tokens"],
                    "overlapping token columns")
        else:
            require(r["content_tokens"] is None, "unsubstantiated split")
    for k in ("prompt_tokens","content_tokens","reasoning_tokens"):
        values = [r[k] for r in rows]
        require(used[k] == (None if None in values else sum(values)), k)
    require(used["tokens"] == sum(r["prompt_tokens"]+r["completion_tokens"] for r in rows)
            and used["charged_tokens"] == sum(r["content_tokens"] if r["content_tokens"] is not None
                                               else r["completion_tokens"] for r in rows), "token total")


def requests(folder, run):
    mode = run["context"]["thinking"]
    rows = []
    for path in folder.rglob("request-state.json"):
        row = read(path)
        req, reply = path.with_name("request.json"), path.with_name("response.json")
        require(row["request_sha256"] == sha(req) and row["response_sha256"] == sha(reply)
                and row["thinking"] == mode and
                read(req)["chat_template_kwargs"]["enable_thinking"] == (mode == "on"), "request binding")
        raw = read(reply)["usage"]
        details = raw.get("completion_tokens_details") or {}
        require(raw["prompt_tokens"] == row["prompt_tokens"]
                and raw["completion_tokens"] == row["completion_tokens"]
                and details.get("reasoning_tokens",raw.get("reasoning_tokens")) == row["reasoning_tokens"],
                "server usage mismatch")
        rows.append(row)
    check_usage(rows,run["usage"])
    return dict(truncated=sum(r["finish_reason"] == "length" for r in rows),
                model_seconds=sum(r["elapsed_s"] for r in rows), **run["usage"])


def receipt_times(receipt, pci):
    require(receipt["pci"] == pci and sha(receipt["report"]) == receipt["report_sha256"]
            and receipt["status"] == "provisional_pass", "unverified measurement")
    data = read(receipt["report"])
    require(data["source_candidate_id"] == receipt["candidate_id"], "wrong measurement")
    return call_times(data)


def pilot(root: Path, task: str, index: int):
    cfg = cohort()
    place = cfg["tasks"][task]
    pci = place["pci"]
    commit = read(root/"deployment.json")["commit"]
    prefix = root/"observations/q07"/stem(task,index)
    rows, anchor, times, identity = {}, None, None, None
    dest = root/"observations"/("v7-reference-"+str(place["card"]))
    reference = None
    if (dest/"result.json").is_file():
        ref = read(dest/"result.json")
        device(dest/"device-selection.json",place)
        require(ref["context"]["task_key"] == task and ref["context"]["commit"] == commit
                and ref["initial"]["origin"] == "v7_v2_frozen_packages", "wrong reference")
        reference = receipt_times(ref["initial"]["receipts"]["final"], pci)
    for label in ("origin","origin-on","HW","HW-on","M2"):
        folder = prefix.with_name(prefix.name+label)
        path = folder/"result.json"
        if not path.is_file():
            rows[label] = unfinished(folder,place["card"])
            continue
        run = read(path)
        ctx, s = run["context"],run["initial"]
        device(folder/"device-selection.json",place)
        require(ctx["commit"] == commit and ctx["index"] == index and ctx["task_key"] == task
                and ctx["pci"] == pci and ctx["cohort"] == digest(cfg)
                and ctx["thinking"] == ("on" if label.endswith("-on") else "off")
                and not run["formal_performance_eligible"], "unpaired experiment")
        row = rows[label] = dict(cost=requests(folder,run),seconds=run["elapsed"],source=sha(path))
        if label.startswith("origin"):
            b = s["initial_receipt"]
            current = receipt_times(b,pci)
            require(b["candidate_id"] == s["reload"]["candidate_id"]
                    and s["reload"]["status"] == "provisional_pass", "reload")
            row.update(status="passed" if run["within_budget"] else "budget_stop",
                       autonomous=s["autonomous"],attempts=s["attempts"], **shape_metrics(b["wall"]))
            if label=="origin":
                anchor,times,identity=b,current,s["snapshot_id"]
            continue
        require(ctx["arm"] == "M2" and ctx["planner"] == ("m2" if label=="M2" else "hw_bottleneck")
                and anchor is not None and s["baseline"] == anchor
                and read(folder/"provenance.json")["snapshot_id"] == identity, "foreign origin")
        current = receipt_times(s["final"],pci)
        steps = s["rounds"]
        for i,step in enumerate(steps,1):
            turn = folder/f"round-{i:02d}"
            require(read(turn/"settled.json") == step, "round mismatch")
            if (turn/"binding.json").is_file():
                lock = read(turn/"binding.json")
                require(lock["context"] == ctx and lock["parent_bundle"] == step["parent_id"]
                        and lock["round"] == i and lock["offer"] == digest(read(turn/"offer.json"))
                        and lock["hypothesis"] == digest(read(turn/"decision.json")), "wrong round binding")
        terminal = folder/f"round-{len(steps)+1:02d}"/"offer.json"
        blocked = read(terminal)["blocked"] if terminal.is_file() else {}
        row.update(status=outcome(s, blocked=blocked) if run["within_budget"] else "budget_stop",
                   stop=s["stop"], terminal_blocked=blocked,
                   released=s["release"], rounds=len(steps), promotions=sum(t["promote"] for t in steps),
                   vs_origin=ratio(times,current), vs_v7=ratio(reference,current) if reference else None,
                   actions=dict(Counter(t.get("action","none") for t in steps)),
                   reasons=dict(Counter(k for t in steps for k in t.get("reasons",[]))),
                   changed_isa=dict(Counter(t.get("action") for t in steps if any(
                       not v["same_text"] for v in t.get("isa_delta",{}).values()))),
                   **shape_metrics(s["final"]["wall"]))
    return dict(task=task,index=index,pci=pci,commit=commit,rows=rows,formal_performance_eligible=False)


if __name__ == "__main__":
    import sys
    print(json.dumps(pilot(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3])),sort_keys=True))
