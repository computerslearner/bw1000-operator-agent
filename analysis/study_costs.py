"""Summarize cumulative search costs and paired lifecycle effects from frozen trials."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from analysis.study_summary import geometric, verified
from agent.backend import comparison_summary
from optimization.thesis_study import record
from runner.observation import digest
from runner.process import save


def search_costs(folder):
    path = folder / "search_matrix.json"
    if not path.is_file():
        return {"prefixes": [], "paired_liveness": [], "unique_trajectories": 0, "physical_attempts": 0, "physical_attempt_seconds": 0.0}
    rows = record(path)["rows"]
    curves = {}
    prefixes = []
    paired = {}
    for row in rows:
        key = (row["task"], row["method"], row["seed"], row["liveness"])
        if key not in curves:
            trial = verified(row["trajectory"], row["trajectory_sha256"])
            best = None
            seconds = 0.0
            failures = 0
            curve = []
            for i, attempt in enumerate(trial["attempts"], 1):
                seconds += attempt["attempt_wall_seconds"]
                us = attempt.get("wall_geomean_us")
                if us is None:
                    failures += 1
                elif best is None or us < best["us"]:
                    best = {"us":us,"candidate_id":attempt["candidate_id"],"plan":attempt["plan"]}
                curve.append({"attempt":i,"failures":failures,"cumulative_seconds":seconds,"best":best})
            curves[key] = curve
        curve = curves[key][:row["budget"]]
        if not curve or len(curve) != row["attempts"]:
            raise ValueError("prefix length differs from recorded search")
        end = curve[-1]
        if end["failures"] != row["failures"] or not math.isclose(end["cumulative_seconds"],row["attempt_seconds"]):
            raise ValueError("prefix cost differs from recorded search")
        prefixes.append({k:row[k] for k in ("task","method","seed","liveness","budget","exhausted")} |
                        {"trajectory":row["trajectory"],"curve":curve})
        paired.setdefault((row["task"],row["method"],row["seed"],row["budget"]),{})[row["liveness"]] = end
    effects = []
    for (task,method,seed,budget), arms in paired.items():
        if not all(arm in arms and arms[arm]["best"] for arm in (False,True)):
            continue
        effects.append({"task":task,"method":method,"seed":seed,"budget":budget,
                        "best_wall_ratio_off_over_on":arms[False]["best"]["us"]/arms[True]["best"]["us"],
                        "seconds_off":arms[False]["cumulative_seconds"],"seconds_on":arms[True]["cumulative_seconds"]})
    return {
        "prefixes": prefixes,
        "paired_liveness": effects,
        "unique_trajectories": len(curves),
        "physical_attempts": sum(len(curve) for curve in curves.values()),
        "physical_attempt_seconds": sum(curve[-1]["cumulative_seconds"] for curve in curves.values()),
    }


def audit_f0_history(campaign, history):
    builds = []
    for event in history:
        result = event["result"]
        if not isinstance(result, dict):
            continue
        if "paired_timing" in result or "screen_gate" in result:
            raise ValueError("F0 received timing or a promotion gate")
        if "outcome" not in result:
            continue
        if result["outcome"] != "equivalent_device_code" or event["kind"] != "patch_result":
            raise ValueError("F0 received a decision outside compile and correctness feedback")
        child = campaign["candidates"][event["candidate_id"]]
        path = Path(child["introduced_by"]) / "device-change.json"
        change = record(path)
        compared = campaign["candidates"][change["comparison_id"]]
        visible = {k: change[k] for k in ("parent_id", "comparison_id", "shapes", "changed_shapes", "equivalent_to")}
        evaluation = verified(child["evaluation"]["path"], child["evaluation"]["sha256"])
        allowed = {"compile": evaluation["compile"]["status"], "correctness": evaluation["correctness"]["status"],
                   "device_change": visible, "outcome": "equivalent_device_code"}
        if result != allowed or change["equivalent_to"] != change["comparison_id"] or change["changed_shapes"]:
            raise ValueError("F0 device equivalence differs from compilation evidence")
        packages = []
        for key, candidate in (("comparison_package", compared), ("child_package", child)):
            binding = change[key]
            package = verified(binding["path"], binding["sha256"])
            if package.pop("manifest") != candidate["manifest"]:
                raise ValueError("F0 compilation evidence used a different source")
            packages.append(package)
        if packages[0] != packages[1] or len(packages[0]["cases"]) != change["shapes"]:
            raise ValueError("F0 equivalence requires identical exported device code for all shapes")
        builds.append({"candidate": event["candidate_id"], "device_change_sha256": digest(path),
                       "comparison_package": change["comparison_package"], "child_package": change["child_package"]})
    return builds


def audit_request(campaign, path, protocol, baseline):
    if not path.exists():
        return {"status":"request_not_dispatched"}
    request = record(path)
    view = json.loads(request["messages"][-1]["content"])
    mode = campaign["spec"]["mode"]
    model = protocol["model"]
    expected = {"model":model["name"],"temperature":model["temperature"],"max_tokens":model["max_tokens"],
                "seed":campaign["spec"]["model_seed"]}
    if (any(request.get(k)!=v for k,v in expected.items()) or view["feedback_mode"]!=mode
            or request["chat_template_kwargs"]["enable_thinking"]!=model["enable_thinking"]
            or view["baseline_id"]!=campaign["baseline"] or view["task"]!=campaign["task"]):
        raise ValueError("actual model request differs from registered arm")
    files = {name:hashlib.sha256(content.encode()).hexdigest() for name,content in view["files"].items()}
    if files != campaign["candidates"][campaign["baseline"]]["files"]:
        raise ValueError("actual model request used different starting source")
    for field, required in (("normal_timing",mode!="F0"),("raw_profile",mode=="F2"),("profile",mode=="F3")):
        if (field in view) != required:
            raise ValueError("request has the wrong feedback channel")
    if mode != "F0":
        from agent.feedback import normal_summary
        if view["normal_timing"] != normal_summary(baseline):
            raise ValueError("dispatched normal timings differ from the common baseline")
    equivalent_builds = audit_f0_history(campaign, view["history"]) if mode == "F0" else []
    trace_hash = None
    if mode in ("F2","F3"):
        ref = campaign["spec"]["profile"]
        profile = verified(ref["path"],ref["sha256"])
        trace_hash = profile["artifacts"]["trace.json"]
        folder = Path(ref["path"]).parent
        if mode=="F2" and (view["raw_profile"]["sha256"]!=trace_hash
                            or view["raw_profile"]["activity"]!=record(folder/"trace.json")):
            raise ValueError("raw prompt differs from the saved trace")
        if mode=="F3":
            from agent.source_workflow import load_profile_context
            facts=load_profile_context(folder)[-1]
            if view["profile"]!=facts:
                raise ValueError("structured prompt differs from the same acquired trace analysis")
    return {"status":"verified","request_sha256":digest(path),"model_settings":expected,
            "system_prompt_sha256":hashlib.sha256(request["messages"][0]["content"].encode()).hexdigest(),
            "source_files":files,"trace_sha256":trace_hash,"compile_equivalences":equivalent_builds}


def posthoc_rounding(folder, campaign):
    if campaign["task"] != "matmul_bias_silu_v1":
        return None
    index = folder / "rounding-audit/results.json"
    if not index.is_file():
        return {"status": "pending"}
    entries = record(index)
    relevant = [row for row in entries["rows"] if row["origin"] in ("registered", campaign["id"])]
    observed = {}
    for row in relevant:
        proof = verified(row["report"], row["sha256"])
        if (proof["candidate"] != row["candidate"] or proof["package_sha256"] != row["package_sha256"]
                or proof["registration_sha256"] != entries["registration_sha256"]):
            raise ValueError("independent rounding audit identity changed")
        observed[row["candidate"]] = {"passed": proof["passed"], "sha256": row["sha256"],
                                      "failed_steps": [k for k,v in proof["cases"].items() if not v["passed"]]}
    best = campaign["best"]
    if best not in observed:
        return {"status": "pending", "candidates": observed}
    eligible = observed[best]["passed"]
    return {"status": "checked", "frozen_selected": best, "frozen_selected_passed": eligible,
            "verified_selection": best if eligible else campaign["baseline"] if observed[campaign["baseline"]]["passed"] else None,
            "candidates": observed}


def feedback_costs(folder):
    matrix = folder / "feedback_matrix.json"
    outcomes = record(matrix)["rows"] if matrix.is_file() else []
    groups = []
    protocol = record(folder / "protocol.json")
    acquisitions = {}
    for stage in sorted((folder / "profiles").glob("*/capture.stage.json")):
        result = record(stage).get("result")
        if result is None:
            continue
        checksum = result["report_sha256"]
        profile = verified(result["report"], checksum)
        trace_path = Path(result["report"]).parent / "trace.json"
        if digest(trace_path) != profile["artifacts"]["trace.json"]:
            raise ValueError("raw Profile trace changed")
        if profile["task_key"] != stage.parent.name or profile["status"] != "captured":
            raise ValueError("invalid Profile acquisition")
        attempt_dir = Path(record(stage)["attempts"][-1]["directory"])
        score_log = attempt_dir / "score" / "process.json"
        score_seconds = record(score_log)["seconds"]
        build_seconds = sum(record(f)["seconds"] for f in attempt_dir.glob("compile-*/process.json"))
        acquisitions[checksum] = {
            "task": profile["task_key"], "shape_id": profile["shape_id"],
            "trace_sha256": profile["artifacts"]["trace.json"],
            "seconds": profile["process"]["seconds"], "scoring_container_seconds": score_seconds,
            "uncached_compile_container_seconds": build_seconds, "groups": [],
        }

    for row in outcomes:
        campaign = record(row["campaign"])
        spec = campaign["spec"]
        if (campaign["baseline"] != row["baseline"] or campaign["status"] != "stopped"
                or spec["mode"] != row["mode"] or campaign["task"] != row["task"]
                or spec["profile"] != row["initial_profile"]):
            raise ValueError("feedback outcome differs from campaign")
        if (spec.get("limits") != protocol["feedback_limits"] or spec.get("model_seed") != row["repeat"]
                or spec.get("matched_actions") is not True or campaign["used"] != row["spent"]):
            raise ValueError("feedback resource limits, actions or assigned seed differ")
        binding = record(folder / (row["task"] + ".baseline.json"))
        if (spec["baseline"] != {"path":binding["evaluation"], "sha256":binding["evaluation_sha256"]}
                or campaign["baseline"] != binding["candidate"]):
            raise ValueError("feedback trial was initialized from a different frozen baseline")
        baseline = verified(binding["evaluation"], binding["evaluation_sha256"])
        usage = row["token_usage"]
        if len(usage) != row["spent"]["model"]:
            raise ValueError("model attempts differ from token usage records")
        known = [u for u in usage if type(u.get("total_tokens")) is int]
        source = row["initial_profile"]
        if bool(source) != (row["mode"] in ("F2", "F3")):
            raise ValueError("wrong Profile channel")
        checksum = source["sha256"] if source else None
        if source:
            capture = acquisitions[checksum]
            if capture["task"] != row["task"] or digest(Path(source["path"])) != checksum:
                raise ValueError("feedback mode used a different source acquisition")
            capture["groups"].append(campaign["id"])
        timings = []
        for turn in campaign["turns"]:
            action = turn.get("action", {})
            for label, proof in action.get("pair_operations", {}).items():
                if not proof:
                    continue
                report = verified(proof["path"], proof["sha256"])
                metrics = comparison_summary(report)
                timings.append({"label":label, "child":action.get("child"),
                                "sha256":proof["sha256"],"geomean_speedup":metrics["geomean_speedup"],
                                "worst_time_regression":metrics["worst_time_regression"]})
        confirmations = [t["geomean_speedup"] for t in timings if t["label"].startswith("confirm-")
                         and t["child"] == row["selected"]]
        if row["selected"] != row["baseline"] and len(confirmations) < 2:
            raise ValueError("selected candidate lacks two confirmation pairs")
        selected_ratio = 1.0 if row["selected"] == row["baseline"] else geometric(confirmations)
        # A sent request with no durable response has unknown latency and usage.
        durations = []
        requests = []
        for turn in campaign["turns"]:
            calls = Path(row["campaign"]).parent / str(turn["number"])
            sent, received = calls / "request.json", calls / "response.json"
            proof = audit_request(campaign, sent, protocol, baseline)
            requests.append({"turn": turn["number"], **proof})
            if sent.exists() and received.exists():
                durations.append(max(0.0, received.stat().st_mtime - sent.stat().st_mtime))
        deliveries_complete = bool(requests) and len(durations) == len(requests) and campaign.get("reason") not in (
            "model_result_unknown", "model_admission_deadline")
        groups.append({
            "all_model_responses_received": deliveries_complete,
            "task":row["task"], "repeat":row["repeat"], "mode":row["mode"],
            "selected_speedup":selected_ratio, "paired_measurements":timings,
            "independent_rounding":posthoc_rounding(folder, campaign),
            "initial_request":requests[0] if requests else {"status":"request_not_dispatched"},
            "requests":requests,
            "known_model_response_seconds":sum(durations),"unknown_model_durations":len(usage)-len(durations),
            "spent":row["spent"], "reported_tokens":sum(u["total_tokens"] for u in known),
            "unknown_usage_calls":len(usage)-len(known),
            "profile_acquisition_seconds":acquisitions[checksum]["seconds"] if source else 0,
            "profile_sha256":checksum, "baseline":row["baseline"], "selected":row["selected"],
            "reason":row["reason"], "campaign_sha256":digest(Path(row["campaign"])),
            "correct_nonbaseline_candidates":sum(c["valid"] for cid, c in campaign["candidates"].items()
                                                 if cid != row["baseline"]),
            "invalid_responses":sum("invalid" in turn for turn in campaign["turns"]),
        })
    by_cell = {(g["task"],g["repeat"],g["mode"]):g for g in groups}
    comparisons = []
    for (task, repeat, mode), raw in by_cell.items():
        if mode != "F2" or (task,repeat,"F3") not in by_cell:
            continue
        structured = by_cell[task,repeat,"F3"]
        if raw["baseline"] != structured["baseline"] or raw["profile_sha256"] != structured["profile_sha256"]:
            raise ValueError("F2 and F3 did not share their source and measured observation")
        comparisons.append({"task":task,"repeat":repeat,"capture_sha256":raw["profile_sha256"],
                            "delivery_complete":raw["all_model_responses_received"] and structured["all_model_responses_received"],
                            "selected_speedup_F3_over_F2":structured["selected_speedup"]/raw["selected_speedup"],
                            "reported_tokens_F3_minus_F2":structured["reported_tokens"]-raw["reported_tokens"],
                            "unknown_usage_calls":raw["unknown_usage_calls"]+structured["unknown_usage_calls"]})
    mode_summary = []
    for key in protocol["tasks"]:
        for mode in protocol["feedback_modes"]:
            completed = [g for g in groups if g["task"]==key and g["mode"]==mode]
            if not completed:
                continue
            mode_summary.append({
                "task":key,"mode":mode,"completed_repeats":sorted(g["repeat"] for g in completed),
                "expected_repeats":protocol["seeds"],"promoted":sum(g["selected"]!=g["baseline"] for g in completed),
                "selected_speedup_geomean":geometric([g["selected_speedup"] for g in completed]),
                "model_calls":sum(g["spent"]["model"] for g in completed),
                "patches":sum(g["spent"]["patch"] for g in completed),
                "reported_tokens":sum(g["reported_tokens"] for g in completed),
                "unknown_usage_calls":sum(g["unknown_usage_calls"] for g in completed),
            })
    system_hashes = {request["system_prompt_sha256"] for g in groups for request in g["requests"]
                     if request["status"] == "verified"}
    if len(system_hashes) > 1:
        raise ValueError("feedback modes used different system prompts")
    return {
        "verified_requests":sum(r["status"]=="verified" for g in groups for r in g["requests"]),
        "undispatched_reservations":sum(r["status"]=="request_not_dispatched" for g in groups for r in g["requests"]),
        "groups": groups, "acquisitions": acquisitions, "F2_F3_pairs": comparisons,"by_task_and_mode":mode_summary,
        "physical_capture_seconds": sum(c["seconds"] for c in acquisitions.values()),
        "physical_profile_container_seconds":sum(c["scoring_container_seconds"] + c["uncached_compile_container_seconds"]
                                                for c in acquisitions.values()),
        "standalone_profile_container_seconds":sum((c["scoring_container_seconds"] + c["uncached_compile_container_seconds"])
                                                   *len(c["groups"]) for c in acquisitions.values()),
        "standalone_capture_seconds": sum(g["profile_acquisition_seconds"] for g in groups),
        "reported_tokens": sum(g["reported_tokens"] for g in groups),
        "unknown_usage_calls": sum(g["unknown_usage_calls"] for g in groups),
    }


def generation_costs(folder):
    path = folder / "generation_matrix.json"
    if not path.exists():
        return {"groups": [], "known_tokens": 0, "unknown_usage_calls": 0}
    groups = []
    for row in record(path)["rows"]:
        state = verified(row["generation"], row["sha256"])
        work = Path(row["generation"]).parent
        if (state["origin"] != "model" or state["task"] != row["task"]
                or state["model_calls"] != row["model_calls"] or state["status"] != row["status"]):
            raise ValueError("generation receipt differs from the model matrix")
        attempts = []
        for index in range(state["model_calls"]):
            directory = work if index == 0 else work / f"repair-{index}"
            sent = directory / "request.json"
            response = directory / "response.json"
            result = {"attempt": index + 1, "request_sha256": digest(sent) if sent.exists() else None,
                      "response_sha256": None, "usage": None}
            if response.exists():
                raw = record(response)
                choice = raw["choices"][0] if raw.get("choices") else {}
                message = choice.get("message") or {}
                usage = raw.get("usage") or {}
                result.update(response_sha256=digest(response), finish_reason=choice.get("finish_reason"),
                              output_text_chars=len(message.get("content") or ""),
                              response_model=raw.get("model"), usage=usage if "total_tokens" in usage else None)
            attempts.append(result)
        groups.append({"task": state["task"], "status": state["status"], "stage": state["stage"],
                       "candidate": state.get("candidate"), "last_error": state.get("error"),
                       "attempts": attempts, "source_evaluation_sha256": state.get("evaluation_sha256")})
    attempts = [a for group in groups for a in group["attempts"]]
    return {"groups": groups, "known_tokens": sum(a["usage"]["total_tokens"] for a in attempts if a["usage"]),
            "unknown_usage_calls": sum(a["usage"] is None for a in attempts)}


def summarize_costs(folder):
    result = {"protocol_sha256": digest(folder / "protocol.json"),
              "search": search_costs(folder), "feedback": feedback_costs(folder), "generation": generation_costs(folder)}
    save(folder / "cost_analysis.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    summarize_costs(cli.parse_args().study.resolve())
