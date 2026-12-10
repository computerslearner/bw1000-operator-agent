"""Run a prepared Qwen source trial and verify its original callable on engineering shapes."""
import hashlib
import json
import math
import re
import time
from pathlib import Path
import urllib.parse
import urllib.request

from agent import generation, generation_flow, source_shape_check
from agent.generation_evidence import checked, read, ref, require_delivery
from optimization.jobs import device_slot
from runner.contract import report_run_id
from runner.process import save


def occupancy(endpoint):
    with urllib.request.urlopen(endpoint + "/metrics", timeout=8) as response:
        body = response.read(2**20 + 1)
    if len(body) > 2**20:
        raise ValueError("oversized vLLM metrics")
    counts = {}
    for kind in ("running", "waiting"):
        pattern = rf"^vllm:num_requests_{kind}(?:\{{[^\n}}]*\}})?[ \t]+(\S+)"
        samples = [float(x) for x in re.findall(pattern, body.decode(), re.M)]
        if not samples or any(not math.isfinite(x) or x < 0 or not x.is_integer() for x in samples):
            raise ValueError(f"missing or invalid {kind} request count")
        counts[kind] = sum(map(int, samples))
    return counts


def admission_mode(folder, state):
    path = folder / "shared-admission.json"
    if not path.exists():
        return "one_request_when_no_waiters"
    binding = read(path)
    if binding != {"id": folder.name, "prepared_sha256": state["prepared_sha256"],
                   "policy": "one_request_when_no_waiters"}:
        raise ValueError("shared admission does not match the frozen trial")
    return binding["policy"]


def check_shapes(folder, state):
    delivery = require_delivery(state, independent=True)
    path = folder / "verified-shapes.json"
    suite = source_shape_check.suite_for(state)
    freeze = ref(suite / "freeze.json")
    inputs = ref(suite / state["task"] / "report.json")
    binding = {"run_id": state["id"], "task": state["task"], "candidate": state["candidate"],
               "pci": delivery["pci"], "delivery": state["delivery_receipt"], "source_hashes": delivery["source_hashes"],
               "freeze": freeze, "input_report": inputs, "verification_module": ref(Path(source_shape_check.__file__))}
    cached = read(path) if path.exists() else {}
    if cached.get("binding") == binding and cached.get("status") in ("verified", "correctness_failed"):
        report_path = checked(cached["report"])
        report = read(report_path)
    else:
        report_path, report = source_shape_check.verify(state["id"])
    if report.get("plan") != state["plan"] or any(report.get(k) != v for k, v in binding.items()):
        raise ValueError("engineering check binding mismatch")
    status = report["status"]
    if status in ("passed", "correctness_failed"):
        cases = source_shape_check.cases_for(state["task"], read(checked(freeze)))
        if read(checked(report["cases"]))["cases"] != cases:
            raise ValueError("engineering case contract mismatch")
        log = checked(report["log"])
        replies = [line[len(source_shape_check.PREFIX):] for line in log.read_text().splitlines()
                   if line.startswith(source_shape_check.PREFIX)]
        if len(replies) != 1:
            raise ValueError("missing unique engineering worker observation")
        observed = json.loads(replies[0])
        if observed["device"]["pci_bus_id"] != binding["pci"] or observed["rows"] != report["rows"]:
            raise ValueError("engineering rows or device differ from worker output")
        ok = source_shape_check.validate_rows(report["rows"], cases, read(checked(inputs))["inputs"])
        if ok != (status == "passed") or report["passed"] is not ok:
            raise ValueError("engineering outcome differs from its rows")
        status = "verified" if ok else "correctness_failed"
    elif status != "verification_error":
        raise ValueError("unknown engineering check status")
    result = {"status": status, "binding": binding, "report": ref(report_path)}
    if state["task"] == "residual_rmsnorm_v1" and status == "verified":
        from agent.generation_residual_rounding import checked_run
        try:
            precision, passed = checked_run(folder, binding, state["plan"], cached.get("residual_rounding"))
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
            result.update(status="verification_error", error=str(error))
        else:
            result["residual_rounding"] = precision
            if not passed:
                result["status"] = "correctness_failed"
    option = read(checked(state["config"])).get("projection_width_validation") if state.get("config") else None
    if option is not None and result["status"] == "verified":
        from agent.generation_projection_widths import checked_run
        try:
            receipt, passed = checked_run(folder,state,option,cached.get("projection_widths"))
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
            result.update(status="verification_error",error=str(error))
        else:
            result["projection_widths"] = receipt
            if not passed:
                result["status"] = "correctness_failed"
    save(path, result)
    return result


def status_view(folder, state):
    """Expose engineering acceptance without changing the underlying development run."""
    marker = folder / "verified-shapes.json"
    if not marker.is_file():
        cfg = read(checked(state["config"])) if state.get("config") else {}
        if not cfg.get("engineering_freeze") and state.get("task") != "swiglu_fp16_v1":
            return state
        status = "pending"
    else:
        record = read(marker)
        status = record["status"]
        if status != "pending":
            binding = record["binding"]
            report = read(checked(record["report"]))
            matches = (binding["run_id"] == state["id"] and binding["task"] == state["task"]
                       and binding["candidate"] == state.get("candidate")
                       and binding["delivery"] == state.get("delivery_receipt")
                       and all(report.get(k) == v for k, v in binding.items()))
            if not matches:
                raise ValueError("engineering status refers to a different source delivery")
            if status == "verified" and (report["status"] != "passed" or report["passed"] is not True):
                raise ValueError("engineering status conflicts with its numerical report")
    if status == "verified" and state.get("config"):
        option = read(checked(state["config"])).get("projection_width_validation")
        if option is not None:
            from agent.generation_projection_widths import checked_run
            _, passed = checked_run(folder,state,option,record.get("projection_widths"),cached_only=True)
            if not passed:
                raise ValueError("verified engineering status conflicts with projection width evidence")
    view = dict(state, engineering_status=status)
    if status != "verified":
        for name in ("deliverable", "correctness_deliverable", "independent_generated_deliverable"):
            view[name] = False
    return view


def require_on_handoff(folder, state):
    marker = folder / "verified-shapes.json"
    if not marker.is_file():
        config = read(checked(state["config"])) if state.get("config") else {}
        if config.get("engineering_freeze") or state.get("task") == "swiglu_fp16_v1":
            raise ValueError("missing engineering shape receipt")
        return
    if check_shapes(folder, state)["status"] != "verified":
        raise ValueError("engineering shape verification required for this trial")


def run(run_id, budget):
    if type(budget) is not int or not 1 <= budget <= 3:
        raise ValueError("total generation budget must be 1..3")
    folder = generation.RUNS / report_run_id(run_id)
    if not (folder / "generation.json").is_file():
        raise ValueError("prepare the trial before verified-run")
    with device_slot(folder / ".generation.lock"):
        state = read(folder / "generation.json")
        cfg = read(checked(state["config"]))["model"]
        if (state.get("origin") != "model" or not state.get("requires_direct_source")
                or cfg.get("api", "chat_completions") != "chat_completions"
                or cfg.get("generation_strategy", "direct") != "direct" or not cfg.get("generation_check_only")):
            raise ValueError("verified-run needs a direct, correctness-only vLLM model trial")
        marker = folder / "verified-shapes.json"
        if not marker.is_file():
            save(marker, {"run_id": run_id, "status": "pending"})
        url = urllib.parse.urlsplit(cfg["base_url"])
        endpoint = urllib.parse.urlunsplit((url.scheme, url.netloc, "", "", ""))
        key = hashlib.sha256(endpoint.encode()).hexdigest()
        lock = generation.RUNS / ".admission" / (key + ".lock")
        repairable = {"numeric_fail", "compile_fail", "preflight_failed", "failed", "model_invalid", "counterexample_fail"}
        while state["status"] in repairable | {"awaiting_model"} and state["model_calls"] < budget:
            event = {"time": time.time(), "before_calls": state["model_calls"]}
            try:
                with device_slot(lock):
                    try:
                        counts = occupancy(endpoint)
                    except (OSError, ValueError) as error:
                        event.update(status="metrics_unavailable", error=type(error).__name__)
                    else:
                        policy = admission_mode(folder, state)
                        busy = counts["waiting"] > 0 or (policy == "idle_only" and counts["running"] > 0)
                        event.update(counts=counts, policy=policy, status="busy" if busy else "admitted")
                    if event["status"] == "admitted":
                        with (folder / "admission.jsonl").open("a") as out:
                            print(json.dumps(event), file=out)
                        before = state["model_calls"]
                        try:
                            if state["status"] == "awaiting_model":
                                state = generation_flow.execute(folder, state)
                            else:
                                state = generation_flow.repair(folder, state, before + 1)
                        except Exception:
                            state = read(folder / "generation.json")
                            if state["model_calls"] != before+1 or state["status"] == "running":
                                raise
                        if state["model_calls"] != before+1:
                            raise ValueError("physical attempt count did not advance by one")
                        continue
            except RuntimeError as error:
                if event.get("status") or str(error) != "HCU reviewed-job slot is busy":
                    raise
                event["status"] = "local_slot_busy"
            with (folder / "admission.jsonl").open("a") as out:
                print(json.dumps(event), file=out)
            return {"id": run_id, "status": "deferred", "reason": event["status"], "model_calls": state["model_calls"]}
        if state["status"] == "provisional_pass":
            proof = check_shapes(folder, state)
            return {"id": run_id, "status": proof["status"], "candidate": state["candidate"],
                    "receipt": ref(folder / "verified-shapes.json"), "model_calls": state["model_calls"]}
        return {"id": run_id, "status": state["status"], "model_calls": state["model_calls"]}
