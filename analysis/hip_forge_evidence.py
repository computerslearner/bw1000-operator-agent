"""Read-only evidence checks for the Q07 development cohort. No model or device invocation."""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import random
from statistics import geometric_mean

from agent.hip_forge_generation import digest, generation_prompt, materialize, schema_for
from agent.hip_forge_protocol import allowances, cohort, plan, within_budget
from agent.hip_forge_runtime import check_repeat, portable_inputs, read, require, restore, sha, verify_safety
from optimization.candidates import CandidateStore
from optimization.hip_forge_profile import metrics
from optimization.hip_geometry_routing import graph_map, verify_routes
from optimization.hip_live_runner import _logical_io_bytes
from runner.contract import ROOT
from runner.timing import weekly_summary
from scripts.hip_safe_baseline import check_report, evaluation_record
from scripts.hip_v7_qwen_baseline import MODEL, URL, wall_values


def device(path, placement):
    data = read(path)
    card, pci = placement["card"], placement["pci"]
    observed, selected = data["observations"], data["selected"]
    require(data["status"] == "selected" and data["policy"] == {
        "max_gpu_busy_percent": 10, "min_free_gib": 40, "preferred_card": card}
        and card in (4, 5, 6, 7) and len(observed) == 8
        and {x["runtime_index"] for x in observed} == set(range(8))
        and len({x["pci_bus_id"] for x in observed}) == 8
        and all(len(x["samples"]) == 5 and len({s["unix_time"] for s in x["samples"]}) == 5
                for x in observed)
        and selected in observed and selected["runtime_index"] == card and selected["pci_bus_id"] == pci
        and all(s["gpu_busy_percent"] <= 10 and s["vram_total_bytes"] - s["vram_used_bytes"] >= 40 << 30
                for s in selected["samples"]), "bad device admission")
    return sha(path)


def timing_row(row):
    """Recompute the complete two-sided sample sequence, not only reported speedups."""
    require(row["timing_protocol_id"] == "weekly-v2.0-event-wall-3r-50e-5x50w-seed17"
            and row["scheduling_seed"] == 17 and row["warmup_per_implementation_per_phase_per_round"] == 20,
            "timer protocol drift")
    by = {"reference": {}, "candidate": {}}
    rng = random.Random(17)
    samples = iter(row["samples"])
    order_log = []
    for i in range(3):
        for metric, n, loops in (("event_single_us", 50, 1), ("wall_group_mean_us", 5, 50)):
            for j in range(n):
                order = list(by)
                rng.shuffle(order)
                order_log.append(dict(round_id=i, sample_id=j, metric=metric, order=order))
                for side in order:
                    s = next(samples, None)
                    require(s is not None and (s["implementation"], s["metric"], s["round_id"],
                            s["sample_id"], s["inner_repeats"]) == (side, metric, i, j, loops),
                            "reordered or missing timing")
                    value = s["elapsed_us"]
                    require((s["group_total_us"] is None if loops == 1
                             else s["group_total_us"] / loops == value), "group duration drift")
                    by[side].setdefault(metric, []).append(value)
    require(next(samples, None) is None and order_log == row["schedule"], "sampling protocol changed")
    require(row["primary_metric"] == "wall_group_mean_us", "unexpected primary metric")
    for side, groups in by.items():
        for key, values in groups.items():
            require(row[side][key] == weekly_summary(values), "changed medians")
    for metric, field in (("event_single_us", "event_speedup"), ("wall_group_mean_us", "wall_speedup")):
        require(row[field] == row["reference"][metric]["median_us"] / row["candidate"][metric]["median_us"],
                "speedup drift")


def raw_timings(report, directory):
    with (directory / "raw_timing.csv").open(encoding="utf8", newline="") as stream:
        lines = csv.DictReader(stream)
        for row in report["timing"]["shapes"]:
            timing_row(row)
            for sample in row["samples"]:
                item = next(lines, None)
                require(item and item["shape_id"] == row["shape_id"]
                        and all(item[k] == str(sample[k]) for k in
                                ("implementation", "metric", "round_id", "sample_id", "inner_repeats"))
                        and float(item["elapsed_us"]) == sample["elapsed_us"], "timing CSV drift")
        require(next(lines, None) is None, "unplanned samples")


def verify_measurement(b, portfolio, *, previous=None, timed=True):
    rp = Path(b["report"])
    require(rp.resolve().is_relative_to(ROOT / "reports/evaluations") and sha(rp) == b["report_sha256"],
            "report path or digest drift")
    raw = read(rp)
    if previous is not None:
        check_repeat(previous, raw)
    store = CandidateStore()
    rec = evaluation_record(portfolio, store.load(b["candidate_id"]))
    check_report(raw, rec, b["pci"], rp.parent, timed=timed)
    verify_routes(portfolio, raw)
    require(b["timed"] == timed and b["run_id"] == raw["run_id"] and b["status"] == raw["status"]
            and b["input_hash"] == raw["inputs"]["manifest_sha256"]
            and b["environment_id"] == raw["environment_id"]
            and b["cases"] == len(raw["correctness"]["cases"]), "unbound measurement")
    if timed:
        require(b["wall"] == wall_values(raw, {r["shape_id"] for r in rec["domain"]}), "wall map drift")
        raw_timings(raw, rp.parent)
    return raw


def call_times(raw):
    """Absolute call times are required when PyTorch references are measured separately."""
    return {r["shape_id"]: r["candidate"]["wall_group_mean_us"]["median_us"]
            for r in raw["timing"]["shapes"]}


def environment(b):
    return {k: b[k] for k in ("pci", "input_hash", "environment_id")}


def verify_profile(folder, anchor):
    data = read(folder / "profile.json")
    raw = read(anchor["report"])
    sid = min(anchor["wall"], key=lambda s: (anchor["wall"][s], s))
    graph = graph_map(raw)[sid]
    require(data["shape_id"] == sid and data["graph"] == graph["graph_sha256"]
            and data["candidate_id"] == anchor["candidate_id"] and data["pci"] == anchor["pci"]
            and data["report"] == anchor["report_sha256"], "foreign PMC")
    logs = {}
    for m in data["modes"]:
        name = m["mode"]
        root = folder / name
        require(sha(root / "profile.log") == m["log_sha256"], "PMC log drift")
        if data["status"] == "matched":
            req = read(root / "request.json")
            require(m["rc"] == 0 and req == {"receipt": anchor, "shape_id": sid, "mode": name}
                    and read(root / "verified.json") == dict(request=digest(req), graph=data["graph"],
                    pci=anchor["pci"], candidate=anchor["candidate_id"]), "PMC proof drift")
            logs[name] = "\n".join(p.read_text(encoding="utf8", errors="replace")
                                   for p in sorted(root.rglob("*")) if p.suffix in (".log", ".txt", ".csv"))
    if data["status"] == "matched":
        dims = next(y["values"] for y in raw["coverage"] if y["shape_id"] == sid)
        require(list(logs) == ["base", "read", "write"]
                and metrics(logs, graph, _logical_io_bytes(raw["task_key"], dims)) == data["metrics"],
                "counter values changed")
    else:
        require(data["metrics"] is None, "invented counters")
    return data


def model_request(path, ctx, role, prompt, spec, limit, payload=None):
    state = read(path / "request-state.json")
    req = read(path / "request.json")
    resp = read(path / "response.json")
    choice = resp["choices"][0]
    supplied = json.loads(req["messages"][-1]["content"])
    require(state["model"] == req["model"] == resp["model"] == ctx["model"] == MODEL
            and state["base_url"] == URL and state["role"] == role and req["seed"] == ctx["seed"]
            and req["temperature"] == 0.2 and req["max_tokens"] == limit
            and state["response_sha256"] == sha(path / "response.json")
            and state["request_sha256"] == sha(path / "request.json")
            and req["messages"] == [{"role": "system", "content": prompt},
                                     {"role": "user", "content": json.dumps(supplied, sort_keys=True,
                                                                           ensure_ascii=False)}]
            and req["response_format"] == {"type": "json_schema", "json_schema": {
                "name": "hip_skeleton_" + role, "strict": True, "schema": spec}}
            and (payload is None or payload == supplied), "model request mismatch")
    expected = {"stop": "complete", "length": "model_output_truncated"}
    require(choice["finish_reason"] == state["finish_reason"] and expected[state["finish_reason"]] == state["status"]
            and all(state[k] == resp["usage"][k] > 0 for k in ("prompt_tokens", "completion_tokens")),
            "incomplete response or missing cost")
    if (path / "call.json").is_file():
        call = read(path / "call.json")
        require(call["role"] == role and call["payload"] == digest(supplied)
                and call["prompt"] == digest(prompt) and call["schema"] == digest(spec), "model binding drift")
    value = None if state["status"] != "complete" else json.loads(choice["message"]["content"])
    return value, supplied, state


def execution(out, *, arm=None):
    cfg = cohort()
    run = read(out / "result.json")
    ctx = read(out / "context.json")
    key, index = ctx["task_key"], ctx["index"]
    req = read(out / "request-plan.json")
    expected = plan({**req, "seed": None})
    deployment = read(ROOT.parent / "deployment.json")
    caps = allowances(cfg, key,mainline=bool(ctx.get("thinking") and arm!="M2"))["search" if arm else "generation"]
    require(req == expected and ctx["commit"] == deployment["commit"] == req["commit"]
            and req["task"] == key and ctx["pci"] == req["pci"] and ctx["seed"] == req["seed"]
            and ctx["run_id"] == "q07/" + out.name and req["out"] == str(out.resolve())
            and ctx["mode"] == req["mode"] == "body" and ctx["cohort"] == digest(cfg)
            and ctx.get("arm") == req["arm"] == arm and ctx == run["context"]
            and ctx["index"] == req["index"] and run["limits"] == caps and run["within_budget"]
            and within_budget(caps, run["usage"], run["elapsed"]) and not run["formal_performance_eligible"],
            "unbound result, arm or budget")
    device(out / "device-selection.json", cfg["tasks"][key])
    v = Path(req["safety"]) / key / "verification.json"
    safety, sid, _ = verify_safety(ROOT.parent / "sealed" / key, v, key, ctx["pci"])
    require(run["safety_id"] == sid and run["safety_verification"] == sha(v), "wrong B")
    return run, safety


def receipt(out, run, states):
    usage = run["usage"]
    require(len(states) == len(list(out.rglob("request-state.json"))) == usage["requests"]
            and sum(s["prompt_tokens"] + s["completion_tokens"] for s in states) == usage["tokens"],
            "request count or token ledger drift")
    ctx = run["context"]
    return dict(task=ctx["task_key"], index=ctx["index"], pci=ctx["pci"], arm=ctx.get("arm", "origin"),
                commit=ctx["commit"], cohort=ctx["cohort"], source=sha(out / "result.json"),
                seconds=run["elapsed"], tokens=usage["tokens"], calls=usage["requests"],
                role_counts=dict(Counter(x["role"] for x in states)),
                truncations=sum(x["finish_reason"] == "length" for x in states),
                model_seconds=sum(x["elapsed_s"] for x in states), formal_performance_eligible=False)


def origin(out):
    run, safety = execution(out)
    ctx, summary = run["context"], run["initial"]
    key = ctx["task_key"]
    gen = read(out / "generation/generation.json")
    ok = gen["autonomous"]
    label = "C0" if ok else "B"
    path = out / (label + ".json")
    require(summary == read(out / "origin.json") and gen["task_key"] == key and gen["mode"] == "body"
            and summary["generation"] == gen["status"] and summary["origin"] == label
            and summary["autonomous"] == ok and summary["attempts"] == len(gen["attempts"]) <= 5
            and read(path)["snapshot_id"] == summary["snapshot_id"]
            and (out / "C0.json").exists() == ok and (out / "B.json").exists() != ok,
            "incorrect generation attribution")
    port, b = restore(path, CandidateStore(), context=ctx, allow_assisted=not ok)
    require(b == summary["initial_receipt"] and summary["candidate_id"] == b["candidate_id"]
            and (b["candidate_id"] == run["safety_id"]) != ok, "wrong initial package")
    raw = verify_measurement(b, port)
    portable_inputs(raw["inputs"])
    second = verify_measurement(summary["reload"], port, previous=raw, timed=False)
    require(graph_map(raw) == graph_map(second) and summary["reload"]["candidate_id"] == b["candidate_id"],
            "wrong reload graph")
    profile = verify_profile(out / "profile", b)
    require(profile == summary["profile"], "changed shared PMC")
    states = []
    for a in gen["attempts"]:
        step = out / "generation" / a["path"]
        if a["status"] == "budget" and not step.is_dir():
            continue
        repair = a["kind"] == "repair"
        value, u, s = model_request(step, ctx, "gen_debugger" if repair else "gen_coder",
                                    generation_prompt("body", repair, key), schema_for("body", repair), 4096)
        states.append(s)
        require(digest(u) == a["payload_hash"] and u["task_key"] == key
                and ("failing_source" in u) == repair and run["safety_id"] not in str(u)
                and safety.variants["__default__"].launch_spec.symbol not in str(u)
                and all(s[k] == a[k] for k in ("prompt_tokens", "completion_tokens"))
                and (a["status"] == "truncated" if value is None else digest(value) == a["response_hash"]),
                "origin cross-contamination or lost charge")
        if a["status"] == "accepted":
            initial = materialize(port.abi, value, "body", key + "_c0_hip")
            require(ok and a == gen["attempts"][-1] and a["path"] == gen["accepted"]
                    and a["receipt"] == b and a["source_hash"] == initial.source_sha256
                    and initial.hip_source == port.variants["__default__"].hip_source
                    and initial.launch_spec == port.variants["__default__"].launch_spec, "substituted C0")
    require(sum(a["status"] == "accepted" for a in gen["attempts"]) == int(ok), "invalid first success")
    return {**receipt(out, run, states), "origin": label, "first": gen["attempts"][0]["status"] == "accepted",
            "stages": [a.get("stage", a["status"]) for a in gen["attempts"]], "candidate": b["candidate_id"],
            "snapshot": summary["snapshot_id"], "initial": b["report_sha256"], "cases": b["cases"],
            "profile": profile["status"], "profile_shape": profile["shape_id"],
            "profile_hash": digest(profile), "wall": b["wall"], "geomean": geometric_mean(b["wall"].values()),
            "full_call_us": call_times(raw), "environment": environment(b)}
