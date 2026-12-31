"""Postflight accounting of repeated Qwen proposals. It never chooses a search action."""
from __future__ import annotations

from collections import Counter
import json

from agent.hip_forge_generation import digest
from agent.hip_forge_runtime import read, require, sha


def proposal_key(lock, response):
    """Compare the submitted implementation with the exact parent, shape set and mechanism held fixed."""
    binding = {k: lock[k] for k in ("parent_bundle", "regime", "regime_version", "source", "mechanism")}
    body = {k: value for k, value in response.items() if k not in ("ticket", "steps", "risk")}
    return digest([binding, body])


def summarize(proposals):
    """Within one verified trajectory. A same-turn retry takes precedence over a cross-turn repeat."""
    seen = {}
    counts = Counter()
    kinds = Counter()
    repeated = []
    for p in proposals:
        key = p["key"]
        counts["decoded"] += 1
        counts["repairs"] += int(p["attempt"] != 0)
        if key in seen:
            old = seen[key]
            same_turn = old["round"] == p["round"]
            counts["same_turn" if same_turn else "other_turn"] += 1
            counts["after_failure"] += int(bool(old["stage"]))
            counts["after_numeric"] += int(old["stage"] == "gate2_published" and old["status"] == "numeric_fail")
            counts["duplicate_tokens"] += p["tokens"]
            counts["duplicate_evaluations"] += int(p["status"] is not None)
            counts["duplicate_builds"] += p["builds"]
            kinds[p["action"]] += 1
            repeated.append({"round": p["round"], "attempt": p["attempt"], "previous": old["round"],
                             "previous_attempt": old["attempt"], "prior_failure": old["stage"],
                             "previous_result": old["status"], "mechanism": p["mechanism"],
                             "group": p["group"], "key": key})
        seen[key] = p
    return {"counts": dict(counts), "actions": dict(kinds), "repeats": repeated}


def proposals(run, reviewed):
    """Bind a previously audited run to the exact decoded response and any real compilation charge."""
    path = run / "result.json"
    require(sha(path) == reviewed["source"], "wrong reviewed result")
    results = read(path)["initial"].get("rounds", [])
    require(len(results) == len(reviewed.get("rounds", [])), "missing reviewed round")
    for n, step in enumerate(results, 1):
        folder = run / f"round-{n:02d}"
        require(step["round"] == n and step == read(folder / "settled.json"), "different round")
        for i, entry in enumerate(step.get("attempts", [])):
            lock = read(folder / "binding.json")
            require(lock["parent_bundle"] == step["parent_id"] and lock["regime"] == step["target"]
                    and lock["mechanism"] == step["mechanism"] and lock["round"] == n, "unbound target")
            trial = folder / f"code-{i}"
            state = read(trial / "request-state.json")
            require(state["response_sha256"] == sha(trial / "response.json") and
                    state["request_sha256"] == sha(trial / "request.json"), "model record drift")
            response = json.loads(read(trial / "response.json")["choices"][0]["message"]["content"])
            require(digest(response) == entry["response"] and response["ticket"] == entry["ticket"]
                    and response["action"] == step["action"], "wrong proposal")
            if "launch_tuple" in response:
                request = read(trial / "request.json")
                offer = json.loads(request["messages"][-1]["content"])["knobs"]
                chosen = response.pop("launch_tuple")
                keys, values = offer["launch_order"], chosen.split("/")
                require(chosen in offer["launch_tuple"] and len(keys) == len(values)
                        and not (response.keys() & set(keys)), "invalid submitted launch tuple")
                response.update(zip(keys, map(int, values)))
            receipt = trial / "challenge/trial/eval_receipt.json"
            status, builds = None, 0
            if receipt.is_file():
                ref = read(receipt)
                require(sha(ref["report_path"]) == ref["report_sha256"], "altered evaluation")
                report = read(ref["report_path"])
                require(report["status"] == ref["status"] and report["source_candidate_id"] == ref["candidate_id"],
                        "unmatched evaluation")
                status = report["status"]
                builds = sum(x["status"] == "passed" for x in report.get("compile", {}).get("shapes", []))
            yield {"round": n, "attempt": i, "key": proposal_key(lock, response), "stage": entry.get("stage"),
                   "action": step["action"], "mechanism": step["mechanism"], "group": step["target"],
                   "tokens": state["prompt_tokens"] + state["completion_tokens"], "status": status, "builds": builds}


def verify(block, hashes):
    """Hash-pinned search receipts only. No pooling across arms, draws or tasks."""
    rows = {}
    for name, expected in sorted(hashes.items()):
        require(name.rsplit("-", 1)[-1] in ("M", "K", "F") and "/" not in name and "\\" not in name,
                "invalid arm name")
        receipt = block / "q07-audit/arms" / (name + ".json")
        require(sha(receipt) == expected, "unreviewed arm")
        reviewed = read(receipt)["entry"]
        require(name == f'{reviewed["task"]}-d{reviewed["index"]}-{reviewed["arm"]}', "wrong arm identity")
        rows[name] = summarize(proposals(block / "q07" / name, reviewed))
    return rows
