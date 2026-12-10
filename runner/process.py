"""Bound worker logs and lifetime; this is process control, not a security sandbox."""
import json
import os
import signal
import subprocess
import threading
import time


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _terminate_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=2)


def run_command(argv, log_path, *, timeout_seconds, output_limit_bytes, env=None, pass_fds=()):
    if timeout_seconds <= 0 or output_limit_bytes <= 0:
        raise ValueError("timeout and output limit must be positive")
    start = time.monotonic()
    exceeded = threading.Event()
    process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               start_new_session=True, env=env, pass_fds=pass_fds)
    errors = []
    def drain():
        written = 0
        try:
            with open(log_path, "wb") as log:
                while True:
                    chunk = process.stdout.read1(4096)
                    if not chunk:
                        break
                    kept = chunk[:max(0, output_limit_bytes - written)]
                    log.write(kept)
                    log.flush()
                    written += len(kept)
                    if len(kept) < len(chunk):
                        exceeded.set()
        except Exception as exc:
            errors.append(repr(exc))
            exceeded.set()

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    timed_out = False
    owns_signal_handler = threading.current_thread() is threading.main_thread()
    previous_handler = signal.getsignal(signal.SIGTERM) if owns_signal_handler else None
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    if owns_signal_handler:
        signal.signal(signal.SIGTERM, interrupted)
    try:
        while process.poll() is None:
            if exceeded.is_set():
                break
            if time.monotonic() - start >= timeout_seconds:
                timed_out = True
                break
            time.sleep(.01)
    finally:
        # An evaluator can itself own a separately isolated worker session.
        # Propagate cancellation before the outer controller exits.
        try:
            _terminate_group(process)
            reader.join(timeout=2)
            process.stdout.close()
        finally:
            if owns_signal_handler:
                signal.signal(signal.SIGTERM, previous_handler)
    if reader.is_alive() or errors:
        status = "log_error"
    elif exceeded.is_set():
        status = "output_limit"
    elif timed_out:
        status = "timed_out"
    else:
        status = "passed" if process.returncode == 0 else "failed"
    return {"status": status, "returncode": process.returncode,
            "seconds": time.monotonic() - start, "log": str(log_path),
            "output_truncated": exceeded.is_set(), "log_errors": errors}
