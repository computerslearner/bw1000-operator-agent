"""Emit progress around each unchanged case consumed by the device exporter."""
import json
import math
from pathlib import Path
import sys
import time

PREFIX = "HCU_COMPILE_CASE="


def traced_cases(cases):
    for case in cases:
        start = time.monotonic()
        print(PREFIX + json.dumps({"key":case["key"], "phase":"start"}), flush=True)
        yield case
        print(PREFIX + json.dumps({"key":case["key"], "phase":"done",
                                   "seconds":round(time.monotonic() - start, 6)}), flush=True)


def summarize(log, keys):
    """Accept only a prefix of the requested start/done sequence."""
    completed = []
    active = None
    for line in log.splitlines():
        if not line.startswith(PREFIX):
            continue
        try:
            event = json.loads(line[len(PREFIX):])
        except (ValueError, RecursionError):
            return None
        index = len(completed)
        if not isinstance(event, dict) or index >= len(keys) or event.get("key") != keys[index]:
            return None
        if active is None and event.get("phase") == "start":
            active = keys[index]
        elif active is not None and event.get("phase") == "done":
            seconds = event.get("seconds")
            if type(seconds) not in (int, float) or not 0 <= seconds <= 86400 or not math.isfinite(seconds):
                return None
            completed.append({"key":active, "seconds":seconds})
            active = None
        else:
            return None
    if active is None and not completed:
        return None
    return {"completed":completed, "active":active, "total":len(keys)}


if __name__ == "__main__":
    from optimization.device_export import export
    request = json.loads(Path(sys.argv[1]).read_bytes())
    request["cases"] = traced_cases(request["cases"])
    print("HCU_DEVICE_PACKAGE=" + json.dumps(export(request), separators=(",", ":")))
