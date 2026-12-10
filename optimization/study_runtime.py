"""Cooperative admission and progress for a single study directory."""
import json
import hashlib
import math
import time
import urllib.error
import urllib.request
import urllib.parse
from contextlib import contextmanager
from pathlib import Path

from optimization.jobs import device_slot
from runner.process import save


class StudyPaused(Exception):
    pass


class AdmissionExpired(TimeoutError):
    pass


def checkpoint(folder):
    if (folder / ".pause-requested").exists():
        raise StudyPaused("study pause requested")


def progress(folder, operation, phase, **fields):
    save(folder / (operation + ".progress.json"), {"phase": phase, "updated": time.time(), **fields})


def status(folder):
    view = {"pause_requested": (folder / ".pause-requested").exists(), "operations": {}}
    for op in ("search", "feedback", "generation"):
        matrix = folder / (op + "_matrix.json")
        item = {"published": len(json.loads(matrix.read_bytes())["rows"]) if matrix.exists() else 0}
        live = folder / (op + ".progress.json")
        if live.exists():
            item.update(json.loads(live.read_bytes()))
            campaign = item.get("campaign")
            if campaign and item.get("phase") == "model_admitted" and Path(campaign).is_file():
                state = json.loads(Path(campaign).read_bytes())
                if state["turns"]:
                    turn = state["turns"][-1]["number"]
                    work = Path(campaign).parent / str(turn)
                    if (work / "response.json").is_file():
                        item.update(phase="response_received", turn=turn)
                    elif (work / "request.json").is_file():
                        item.update(phase="awaiting_response", turn=turn,
                                    request_seconds=max(0, time.time()-(work/"request.json").stat().st_mtime))
            receipt = item.get("receipt")
            if receipt and Path(receipt).is_file() and item.get("phase") == "evaluating":
                trial = json.loads(Path(receipt).read_bytes())
                if trial.get("attempts"):
                    run = trial["attempts"][-1].get("run_id")
                    from runner.contract import ROOT
                    if run:
                        worker = ROOT / "reports/evaluations" / run
                        for name in ("worker_result.json", "shape-progress.json"):
                            if (worker / name).exists():
                                body = json.loads((worker / name).read_bytes())
                                item["worker" if name.startswith("worker") else "shape"] = (
                                    body.get("stage") if name.startswith("worker") else body)
        view["operations"][op] = item
    return view


def request_counts(text):
    totals = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        key = fields[0].partition("{")[0]
        if key in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
            value = float(fields[-1])
            if not math.isfinite(value) or value < 0 or not value.is_integer():
                return None
            totals[key] = totals.get(key, 0) + int(value)
    return totals if len(totals) == 2 else None


def idle_metrics(text):
    totals = request_counts(text)
    return totals is not None and sum(totals.values()) == 0


@contextmanager
def model_slot(folder, spec, deadline, operation, *, admission_policy="idle_only", **fields):
    def left():
        checkpoint(folder)
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise AdmissionExpired("model admission deadline elapsed before dispatch")
        return seconds

    progress(folder, operation, "waiting_for_model", **fields)
    if admission_policy not in ("idle_only", "one_request_when_no_waiters"):
        raise ValueError("unknown shared model admission policy")
    lock = folder / ".model-admission.lock"
    if admission_policy == "one_request_when_no_waiters":
        from runner.contract import ROOT
        url = urllib.parse.urlsplit(spec["model"]["base_url"])
        endpoint = urllib.parse.urlunsplit((url.scheme, url.netloc, "", "", ""))
        key = hashlib.sha256(endpoint.encode()).hexdigest()
        lock = ROOT / "results/source_generation/.admission" / (key + ".lock")
    while True:
        guard = device_slot(lock, wait_seconds=min(2, left()))
        try:
            guard.__enter__()
            break
        except RuntimeError as error:
            if "slot is busy" not in str(error):
                raise
    try:
        url = spec["model"]["base_url"].removesuffix("/v1") + "/metrics"
        while True:
            timeout = min(5, left())
            try:
                with urllib.request.urlopen(url, timeout=timeout) as response:
                    counts = request_counts(response.read().decode())
                    if counts is not None and counts["vllm:num_requests_waiting"] == 0:
                        if admission_policy == "one_request_when_no_waiters" or sum(counts.values()) == 0:
                            break
            except (OSError, ValueError):
                pass
            time.sleep(min(2, left()))
        left()
        progress(folder, operation, "model_admitted", **{**fields, "admission_policy": admission_policy, "request_counts": counts})
        if fields.get("campaign"):
            directory = Path(fields["campaign"]).parent / "model-admission"
            directory.mkdir(exist_ok=True)
            save(directory / (str(time.time_ns()) + ".json"), {"policy": admission_policy, "counts": counts, "time": time.time()})
        yield
    finally:
        guard.__exit__(None, None, None)
