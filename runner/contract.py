"""Server-owned development contract; no caller-provided tolerances."""
import hashlib
import json
import math
import re
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
TASK_ID = "add_relu_fp32_v1"
TASK_DIR = ROOT / "tasks" / TASK_ID
PATTERNS = {"random", "zeros", "alternating", "tail_probe"}


def report_run_id(run_id=None, *, now=None):
    if run_id is None:
        now = now or datetime.now(ZoneInfo("Asia/Shanghai"))
        return now.strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:6]
    if not re.fullmatch(r"[0-9]{8}_[0-9]{6}_[0-9]{6}_[0-9a-f]{6}", run_id):
        raise ValueError("invalid report run ID")
    return run_id


def positive_integer(value, name, *, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def validate_contract(manifest, policy):
    if manifest.get("task_id") != TASK_ID or manifest.get("split") != "dev":
        raise ValueError("only the registered development task is supported")
    if not manifest.get("cases") or not manifest.get("patterns"):
        raise ValueError("case and pattern lists cannot be empty")
    if len(set(manifest["patterns"])) != len(manifest["patterns"]):
        raise ValueError("duplicate patterns")
    if not set(manifest["patterns"]) <= PATTERNS:
        raise ValueError("unknown pattern")
    rows = []
    for case in manifest["cases"]:
        positive_integer(case["N"], "N")
        if not case.get("seeds"):
            raise ValueError("seed lists cannot be empty")
        for seed in case["seeds"]:
            positive_integer(seed, "seed", minimum=0)
            rows.extend({"N": case["N"], "seed": seed, "pattern": p}
                        for p in manifest["patterns"])
    if len({(r["N"], r["seed"], r["pattern"]) for r in rows}) != len(rows):
        raise ValueError("duplicate cases")
    if (policy.get("dtype"), policy.get("layout"), policy.get("mutate_inputs")) != (
            "float32", "contiguous", False):
        raise ValueError("unsupported numerical contract")
    for key in ("rtol", "atol"):
        value = policy[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("tolerances must be finite nonnegative numbers")
    timing = policy["timing"]
    if timing["policy"] != "normal_call_amortized_wall":
        raise ValueError("unknown timing policy")
    for name, minimum in (("warmup", 0), ("iterations_per_group", 1), ("groups", 3)):
        positive_integer(timing[name], name, minimum=minimum)
    if not 0 < timing["max_relative_iqr"] <= 1:
        raise ValueError("invalid stability threshold")
    if policy["compile_cache"] != "disabled":
        raise ValueError("this development runner requires compilation cache disabled")
    return rows


def load_task():
    manifest = json.loads((TASK_DIR / "cases.json").read_text())
    policy = json.loads((TASK_DIR / "eval_config.json").read_text())
    return validate_contract(manifest, policy), policy


def hash_files(paths):
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def evaluation_task(task_key=TASK_ID, scope="dcu"):
    from runner.task_registry import get_task_adapter
    adapter = get_task_adapter(task_key)
    rows, policy = adapter.load_contract(scope)
    return rows, policy, adapter.directory, adapter.metadata
