"""Cooperative admission and progress for a single study directory."""
import json
import math
import time
import urllib.error
import urllib.request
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


def idle_metrics(text):
    totals = {}
    for line in text.splitlines():
        key = line.partition("{")[0]
        if key in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
            value = float(line.rsplit(None, 1)[1])
            if not math.isfinite(value) or value < 0:
                return False
            totals[key] = totals.get(key, 0) + value
    return len(totals) == 2 and sum(totals.values()) == 0


@contextmanager
def model_slot(folder, spec, deadline, operation, **fields):
    def left():
        checkpoint(folder)
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise AdmissionExpired("model admission deadline elapsed before dispatch")
        return seconds

    progress(folder, operation, "waiting_for_model", **fields)
    lock = folder / ".model-admission.lock"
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
                    if idle_metrics(response.read().decode()):
                        break
            except (OSError, ValueError):
                pass
            time.sleep(min(2, left()))
        left()
        progress(folder, operation, "model_admitted", **fields)
        yield
    finally:
        guard.__exit__(None, None, None)
