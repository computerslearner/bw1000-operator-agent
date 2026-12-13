"""Exclusive reviewed HCU jobs with durable operation receipts."""
import fcntl
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path

from runner.contract import ROOT, report_run_id
from runner.observation import digest
from runner.process import save

LOCK = ROOT / "results/source_optimization/.hcu-device.lock"


class ReportPublicationError(RuntimeError):
    """The scored report is staged and its directory could not be published."""


def publish_report(source, target):
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
    except OSError as error:
        raise ReportPublicationError(f"report publication pending: {source} -> {target}: {error}") from error


@contextmanager
def _file_slot(path=LOCK, *, wait_seconds=0):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        if wait_seconds:
            # util-linux flock takes the inherited open file description, queuing in the kernel.
            acquired = subprocess.run(["flock","-w",str(wait_seconds),str(stream.fileno())],
                                      pass_fds=(stream.fileno(),),check=False)
            if acquired.returncode != 0:
                raise RuntimeError("HCU reviewed-job slot is busy")
        else:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("HCU reviewed-job slot is busy") from error
        yield stream.fileno()


@contextmanager
def device_slot(path=LOCK, *, wait_seconds=0):
    from contextlib import ExitStack
    import os
    import re
    with ExitStack() as stack:
        # Model, run-state and candidate-store mutexes never acquire a GPU card.
        if Path(path) == LOCK and os.environ.get("HLK_STAGE_CARD_LOCK") == "1":
            pci = os.environ["HLK_DEVICE_PCI"]
            if not re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", pci):
                raise ValueError("Invalid physical PCI for the stage lock")
            card = LOCK.parent / (".card-" + pci.replace(":", "_") + ".lock")
            stack.enter_context(_file_slot(card, wait_seconds=max(wait_seconds,1800)))
        slot = stack.enter_context(_file_slot(path, wait_seconds=wait_seconds))
        yield slot


def receipt_result(receipt):
    path = Path(receipt["report"])
    if digest(path) != receipt["report_sha256"]:
        raise ValueError("recorded operation report changed")
    return path, json.loads(path.read_bytes())


def complete_stage(record_path, record, path, report):
    record["result"] = {"report": str(path), "report_sha256": digest(path)}
    record["attempts"][-1].update(status="completed", result_status=report["status"])
    save(record_path, record)
    return path, report


def run_stage(directory, name, arguments, invoke, *, maximum_attempts=2, recover=None):
    """Resume from completed reports. Preserve each attempt and bound retries."""
    record_path = directory / f"{name}.stage.json"
    record = (json.loads(record_path.read_bytes()) if record_path.exists()
              else {"arguments": arguments, "attempts": []})
    if record["arguments"] != arguments:
        raise ValueError("stage arguments changed")
    if "result" in record:
        return receipt_result(record["result"])
    attempts = record["attempts"]
    if recover is not None and attempts and "run_id" in attempts[-1]:
        result = recover(attempts[-1]["run_id"])
        if result is not None:
            return complete_stage(record_path, record, *result)
    if len(attempts) >= maximum_attempts:
        raise RuntimeError(f"{name} attempt budget exhausted")
    folder = directory / f"{name}-{len(attempts)+1}"
    folder.mkdir(exist_ok=True)
    attempt = {"directory": str(folder), "status": "started"}
    invoke_options = {}
    if recover is not None:
        invoke_options["run_id"] = attempt["run_id"] = report_run_id()
    attempts.append(attempt)
    save(record_path, record)
    try:
        result = invoke(folder, *arguments, **invoke_options)
    except BaseException:
        attempt["status"] = "interrupted_or_failed"
        save(record_path, record)
        raise
    return complete_stage(record_path, record, *result)
