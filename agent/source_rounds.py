"""Prepare a second source proposal from an existing reviewed session."""
import argparse
import json
import re
import uuid
from pathlib import Path

from agent.advisor import Advisor, reasoning_usage
from agent.backend import comparison_summary
from agent.source_workflow import (SESSIONS, SYSTEM, apply_proposal, approved_candidate, load_profile_context,
                                   open_session, proposal_context)
from optimization.candidates import CandidateStore
from optimization.jobs import device_slot
from runner.contract import ROOT
from runner.observation import digest, evaluation_report
from runner.process import save

TASKS = SESSIONS / "tasks"


def history_context(mode, candidate_id, evaluation, timing):
    history = {"candidate_id": candidate_id, "compile": evaluation["compile"]["status"],
               "correctness": evaluation["correctness"]["status"]}
    ids = {"round:1:correctness"}
    if mode != "F0" and timing is not None:
        history["paired_timing"] = timing
        ids.add("round:1:paired_timing")
    return history, ids


def previous_mode(state, request):
    payload = json.loads(request["messages"][-1]["content"])
    observed = ("F3" if "profile" in payload else "F2" if "raw_profile" in payload
                else "F1" if "normal_timing" in payload else "F0")
    if (state.get("feedback_mode", observed) != observed
            or payload.get("feedback_mode", observed) != observed):
        raise ValueError("feedback mode differs from the original model request")
    return observed


def build_round(session_id):
    directory, state = open_session(session_id)
    validation_path = directory / "validation.json"
    validation = json.loads(validation_path.read_bytes())
    if (state["session_id"] != session_id or validation["session_id"] != session_id
            or validation["candidate_id"] != state["candidate_id"]):
        raise ValueError("validation belongs to a different session or candidate")
    child = approved_candidate(directory, state, validation["reviewed_patch_sha256"])
    profile = Path(state["profile_directory"])
    task, base_path, baseline, base_hash, parent, facts = load_profile_context(profile)
    if (parent.id != state["parent_id"] or base_hash != state["parent_report_sha256"]
            or base_path != Path(state["parent_report"]) or baseline["plan"] != state["plan"]):
        raise ValueError("baseline or Profile belongs to another round")
    eval_path, evaluation, eval_hash = evaluation_report(validation["evaluation"])
    if (evaluation.get("source_candidate_id") != child.id
            or evaluation.get("source_manifest_sha256") != child.manifest_sha256
            or evaluation.get("task_key") != task.key or evaluation.get("plan") != state["plan"]
            or eval_hash != validation["evaluation_sha256"]):
        raise ValueError("evaluated candidate differs from the reviewed patch")
    attempt = directory / f"proposal-{len(state['attempts'])}"
    request_path = attempt / "request.json"
    first_request = json.loads(request_path.read_bytes())
    mode = previous_mode(state, first_request)
    config_path = Path(state.get("model_config", ROOT / "configs/agent_reduce_sum.json")).resolve()
    if not config_path.is_relative_to(ROOT / "configs"):
        raise ValueError("model configuration outside configs")
    config_hash = digest(config_path)
    config = json.loads(config_path.read_bytes())["model"]
    if (config_hash != state.get("model_config_sha256", config_hash)
            or config["name"] != first_request["model"]):
        raise ValueError("model configuration changed")
    sources = [directory / "session.json", validation_path, base_path, eval_path, request_path,
               directory / "proposal.diff", profile / "metadata.json", profile / "analysis.json",
               profile / "trace.json", config_path]
    timing = None
    if "comparison" in validation:
        pair_path = Path(validation["comparison"]).resolve()
        if (not pair_path.is_relative_to(ROOT / "reports/comparisons")
                or digest(pair_path) != validation["comparison_sha256"]):
            raise ValueError("comparison path or checksum changed")
        pair = json.loads(pair_path.read_bytes())
        expected = [(str(base_path), base_hash, parent.id), (str(eval_path), eval_hash, child.id)]
        actual = [(r["path"], r["sha256"], r["source_candidate_id"]) for r in pair["input_reports"]]
        if actual != expected or pair["experiment"] != "source-bundle" or pair["task_key"] != task.key:
            raise ValueError("paired reports do not match the two candidates")
        timing = comparison_summary(pair)
        sources.append(pair_path)

    history, ids = history_context(mode, child.id, evaluation, timing)
    history["tested_diff"] = (directory / "proposal.diff").read_text()
    feedback_path = directory / "result-feedback/review.json"
    if mode == "F3" and feedback_path.exists():
        feedback = json.loads(feedback_path.read_bytes())
        if feedback["validation_sha256"] != digest(validation_path):
            raise ValueError("model feedback refers to another validation")
        history["previous_model_interpretation"] = feedback["result"]
        sources.append(feedback_path)
    payload, evidence = proposal_context(task, baseline, parent, facts, mode=mode, profile=profile,
                                        allow_patch=True, instruction="Use the previous experiment to choose a new, testable edit.")
    payload.update(round_number=2, parent_id=parent.id, previous_round=history,
                   parent_selection="Resume from the evaluated baseline. The previous patch has no independent confirmation.",
                   evidence_ids=sorted(evidence | ids))
    request = Advisor(config, system=SYSTEM).request_data(payload)
    record = {"session_id": session_id, "task_key": task.key, "feedback_mode": mode,
              "baseline_id": parent.id, "parent_id": parent.id, "confirmed_improvement_id": None,
              "rounds": [{"number": 1, "session_id": session_id, "candidate_id": child.id,
                          "validation": str(validation_path)},
                         {"number": 2, "parent_id": parent.id, "action": "request_proposal"}],
              "model_config": str(config_path), "sources": {str(path): digest(path) for path in sources}}
    return record, request


def prepare(session_id):
    if not re.fullmatch(r"[0-9a-f]{32}", session_id):
        raise ValueError("invalid source session ID")
    folder = TASKS / session_id
    with device_slot(folder / ".lock"):
        state_path, request_path = folder / "task.json", folder / "request.json"
        if state_path.exists():
            record = json.loads(state_path.read_bytes())
            for path, checksum in record["sources"].items():
                if digest(path) != checksum:
                    raise ValueError("round evidence changed: " + path)
            if request_path.exists():
                if digest(request_path) != record["request_sha256"]:
                    raise ValueError("prepared model request changed")
                return record, folder
        rebuilt, request = build_round(session_id)
        save(request_path, request)
        rebuilt.update(schema_version=1, task_id=session_id, status="round_2_ready",
                       request_sha256=digest(request_path))
        if state_path.exists() and rebuilt != record:
            raise ValueError("reconstructed round changed")
        save(state_path, rebuilt)
        return rebuilt, folder


def reported_usage(path):
    try:
        data = json.loads(path.read_bytes())
    except (UnicodeDecodeError, ValueError):
        return {}
    if isinstance(data, dict) and data.get("object") == "response":
        from agent.responses_api import usage
        return usage(data)
    raw = data.get("usage") if isinstance(data, dict) else None
    return {key: raw[key] for key in ("total_tokens", "completion_tokens", "prompt_tokens")
            if isinstance(raw, dict) and type(raw.get(key)) is int and raw[key] >= 0} | reasoning_usage(raw if isinstance(raw, dict) else {})


def second_session_id(task_id):
    return uuid.uuid5(uuid.NAMESPACE_URL, "hlk/source-rounds/" + task_id + "/2").hex


def describe(record, folder):
    session = second_session_id(record["task_id"])
    result = {"task_id": record["task_id"], "status": record["status"], "request": str(folder / "request.json"),
              "request_sha256": record["request_sha256"], "session_id": session}
    state_path = SESSIONS / session / "session.json"
    if state_path.exists():
        state = json.loads(state_path.read_bytes())
        if state.get("round_request_sha256") != record["request_sha256"]:
            raise ValueError("second-round session request changed")
        attempts = state["attempts"]
        tokens = 0
        for index, attempt in enumerate(attempts, start=1):
            usage = attempt.get("usage") or {}
            response = state_path.parent / f"proposal-{index}" / "response.json"
            if not usage and response.is_file():
                usage = reported_usage(response)
            if "total_tokens" not in usage:
                tokens = None
                break
            tokens += usage["total_tokens"]
        result.update(status=state["status"], candidate_id=state.get("candidate_id"),
                      completed_attempts=len(attempts), reported_total_tokens=tokens)
    return result


def submit(record, folder, *, retry_invalid=False):
    session_id = second_session_id(record["task_id"])
    directory = SESSIONS / session_id
    with device_slot(folder / ".lock"):
        _, first = open_session(record["session_id"])
        request = json.loads((folder / "request.json").read_bytes())
        config_path = Path(record["model_config"])
        config = json.loads(config_path.read_bytes())["model"]
        advisor = Advisor(config, system=SYSTEM)
        payload = json.loads(request["messages"][-1]["content"])
        if advisor.request_data(payload) != request or digest(folder / "request.json") != record["request_sha256"]:
            raise ValueError("model request changed before dispatch")
        _, baseline, checksum = evaluation_report(first["parent_report"])
        if checksum != first["parent_report_sha256"]:
            raise ValueError("parent evaluation changed")
        parent = CandidateStore().load(record["parent_id"], task_key=record["task_key"],
                                       task_hash=baseline["task_hash"])
        state_path = directory / "session.json"
        if state_path.exists():
            state = json.loads(state_path.read_bytes())
            if state.get("round_request_sha256") != record["request_sha256"]:
                raise ValueError("second-round session request changed")
            if state["status"] == "proposal_failed" and retry_invalid and len(state["attempts"]) == 1:
                state["status"] = "proposing"
                save(state_path, state)
            if state["status"] != "proposing":
                return state
        else:
            directory.mkdir(exist_ok=True)
            state = {key: first[key] for key in ("schema_version", "task_key", "parent_id", "parent_report",
                                                "parent_report_sha256", "profile_directory", "plan")}
            state.update(session_id=session_id, task_id=record["task_id"], round_number=2,
                         feedback_mode=record["feedback_mode"], round_request_sha256=record["request_sha256"],
                         model_config=str(config_path), model_config_sha256=digest(config_path),
                         status="proposing", attempts=[])
            save(state_path, state)
        if state["attempts"]:
            payload["previous_error"] = state["attempts"][-1]["error"]
            payload["retry_instruction"] = ("Return one plain JSON object starting with { and ending with }. "
                                            "Use exact complete lines from files, including the final newline. "
                                            "A change to a build default overridden by the plan has no effect. "
                                            "Use advise if the evidence does not support a valid new edit.")
        attempt = directory / f"proposal-{len(state['attempts'])+1}"
        attempt.mkdir(exist_ok=True)
        sent, response = attempt / "request.json", attempt / "response.json"
        if sent.exists() and json.loads(sent.read_bytes()) != advisor.request_data(payload):
            raise ValueError("recorded outbound request changed")
        if sent.exists() and not response.exists():
            raise RuntimeError("model request already dispatched, response unavailable")
        usage = {}
        try:
            if response.exists():
                decision, usage = advisor.parse_response(response.read_bytes(), sent.stat().st_size)
            else:
                decision, usage = advisor.propose(payload, attempt, config["timeout_seconds"])
            save(attempt / "decision.json", decision)
            apply_proposal(directory, state, parent, decision, set(payload["evidence_ids"]), True)
            state["attempts"].append({"usage": usage})
        except ValueError as error:
            if not usage and response.is_file():
                usage = reported_usage(response)
            state["status"] = "proposal_failed"
            state["attempts"].append({"error": str(error), "usage": usage})
        save(state_path, state)
        return state


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("session_id", help="completed first-round source session")
    cli.add_argument("--submit", action="store_true", help="dispatch the prepared request once")
    cli.add_argument("--retry-invalid", action="store_true", help="allow a second call after an invalid response")
    args = cli.parse_args()
    if args.retry_invalid and not args.submit:
        cli.error("--retry-invalid requires --submit")
    record, folder = prepare(args.session_id)
    if args.submit:
        submit(record, folder, retry_invalid=args.retry_invalid)
    result = describe(record, folder)
    print(json.dumps(result))
    return 2 if result["status"] == "proposal_failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
