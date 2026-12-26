"""Validate the current BW1000 development-freeze candidate and write a manifest.

The manifest deliberately keeps the status ``development_freeze_candidate``.
It records the two eligible candidate-bound windows, the retained 99/100 raw
window, and every remaining formal gate.  It never promotes diagnostic timing
to formal P7/P8 evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner.contract import ROOT


DEFAULT_PREFLIGHT = ROOT / "tmp/2026-12-19-diverse-g0-v1-implementation/2026-12-19-optimization-round2/final-preflight/development-freeze-preflight.json"
DEFAULT_OUTPUT = ROOT / "流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/all_v2/development-freeze-v1.json"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git_revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def validate(preflight: dict, preflight_path: Path) -> dict:
    if preflight.get("schema_version") != "development-freeze-preflight-v3":
        raise ValueError("expected candidate-bound development-freeze-preflight-v3")
    coverage = preflight.get("coverage", {})
    if coverage.get("task_count") != 10 or coverage.get("shape_count_per_window") != 100:
        raise ValueError("candidate freeze must cover ten tasks and one hundred shapes")
    if coverage.get("candidate_bound_full_windows") != 3 or coverage.get("strict_pass_windows") != 2:
        raise ValueError("candidate-bound window count changed")
    if not coverage.get("all_compile_pass") or not coverage.get("all_correctness_pass"):
        raise ValueError("candidate-bound compile or correctness gate failed")
    if not coverage.get("eligible_windows_all_shapes_pass"):
        raise ValueError("eligible windows do not pass every shape")
    all_records = preflight.get("candidate_binding", {}).get("records", {})
    consistency = preflight.get("candidate_binding", {}).get("consistency", {})
    v2_tasks = sorted(task for task, info in consistency.items() if info.get("shape_set_sha256"))
    records = {task: all_records[task] for task in v2_tasks if task in all_records}
    if len(records) != 10 or not preflight.get("candidate_binding", {}).get("all_manifest_match"):
        raise ValueError("candidate binding manifest audit is incomplete")
    source_files = {}
    for task, record in records.items():
        entry = record.get("entry")
        expected = record.get("files", {}).get(entry)
        path = ROOT / "kernels" / "hcu" / entry
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"maintained source does not match candidate binding for {task}")
        if not consistency.get(task, {}).get("stable_candidate"):
            raise ValueError(f"candidate changed across windows for {task}")
        source_files[str(path.relative_to(ROOT)).replace("\\", "/")] = expected
    gates = preflight.get("gates", {})
    required_pass = (
        "candidate_store_registration",
        "candidate_id_and_manifest_audit",
        "same_physical_pci",
        "explicit_native_library_binding",
        "independent_full_window_confirmation",
        "raw_window_event_retained",
    )
    if any(gates.get(key) != "passed" for key in required_pass):
        raise ValueError("a passed development gate is missing")
    blockers = [key for key, value in gates.items() if value not in ("passed",)]
    evidence = {
        "preflight": str(preflight_path.relative_to(ROOT)).replace("\\", "/"),
        "preflight_sha256": digest(preflight_path),
    }
    for key, relative in {
        "candidate_bound_evidence": "tmp/2026-12-19-diverse-g0-v1-implementation/2026-12-19-softmax-stability-and-freeze-preflight/candidate-bound-card6/candidate-bound-evidence.tar.gz",
        "candidate_bound_reports": "tmp/2026-12-19-diverse-g0-v1-implementation/2026-12-19-softmax-stability-and-freeze-preflight/candidate-bound-card6/candidate-bound-reports.tar.gz",
    }.items():
        path = ROOT / relative
        evidence[key] = relative
        evidence[key + "_sha256"] = digest(path) if path.is_file() else None
    return {
        "schema_version": "operator-development-release-v1",
        "release_id": "bw1000-development-freeze-20261222",
        "status": "development_freeze_candidate",
        "formal_performance_eligible": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_revision": git_revision(),
        "source_files": source_files,
        "candidate_bindings": records,
        "device": preflight["device"],
        "backend_binding": preflight["backend_binding"],
        "coverage": coverage,
        "eligible_windows": preflight.get("eligible_windows", []),
        "raw_window_events": preflight.get("raw_window_events", {}),
        "evidence": evidence,
        "gates": gates,
        "blockers": blockers,
        "decision_rule": "仅在 blockers 为空、官方隔离镜像存在、设备包产生可加载 gfx936 ELF、v2 source-bundle 全部完成且正式发布入口通过后，才允许改成 formal_performance_eligible=true",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    preflight_path = args.preflight.resolve()
    if not preflight_path.is_file():
        raise SystemExit(f"missing preflight: {preflight_path}")
    record = validate(json.loads(preflight_path.read_text(encoding="utf-8")), preflight_path)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": record["status"], "output": str(output), "blockers": record["blockers"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
