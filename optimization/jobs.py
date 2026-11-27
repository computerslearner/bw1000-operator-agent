"""Exclusive reviewed HCU jobs with durable operation receipts."""
import fcntl
import json
from contextlib import contextmanager
from pathlib import Path

from runner.contract import ROOT
from runner.observation import digest
from runner.worker import save

LOCK = ROOT / "results/source_optimization/.hcu-device.lock"


@contextmanager
def device_slot(path=LOCK):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("HCU reviewed-job slot is busy") from error
        yield


def receipt_result(receipt):
    path = Path(receipt["report"])
    if digest(path) != receipt["report_sha256"]:
        raise ValueError("recorded operation report changed")
    return path, json.loads(path.read_bytes())


def run_stage(directory, name, arguments, invoke, *, maximum_attempts=2):
    """Resume from completed reports. Preserve each attempt and bound retries."""
    record_path = directory / f"{name}.stage.json"
    record = (json.loads(record_path.read_bytes()) if record_path.exists()
              else {"arguments": arguments, "attempts": []})
    if record["arguments"] != arguments:
        raise ValueError("stage arguments changed")
    if "result" in record:
        return receipt_result(record["result"])
    attempts = record["attempts"]
    if len(attempts) >= maximum_attempts:
        raise RuntimeError(f"{name} attempt budget exhausted")
    folder = directory / f"{name}-{len(attempts)+1}"
    folder.mkdir(exist_ok=True)
    attempts.append({"directory": str(folder), "status": "started"})
    save(record_path, record)
    try:
        path, report = invoke(folder, *arguments)
        record["result"] = {"report": str(path), "report_sha256": digest(path)}
        attempts[-1].update(status="completed", result_status=report["status"])
    except BaseException:
        attempts[-1]["status"] = "interrupted_or_failed"
        raise
    finally:
        save(record_path, record)
    return path, report
