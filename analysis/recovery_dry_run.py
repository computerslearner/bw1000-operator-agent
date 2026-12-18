"""Print the checks for a future repair resume without network, compiler or GPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def dry_run(*, config: Path, freeze: Path, hardware: Path, service_gate: Path,
            expected_branch: str | None = None, expected_commit: str | None = None) -> dict[str, Any]:
    gate = json.loads(service_gate.read_text(encoding="utf-8")) if service_gate.is_file() else {}
    branch = subprocess.run(["git", "branch", "--show-current"], capture_output=True, text=True, check=False).stdout.strip()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    checks = {
        "config_exists": config.is_file(), "freeze_exists": freeze.is_dir(),
        "freeze_sha256": _sha(freeze / "plan.json") if freeze.is_dir() else None,
        "hardware_snapshot_exists": hardware.is_file(),
        "service_gate_exists": service_gate.is_file(),
        "real_repair_allowed": gate.get("real_repair_allowed") is True,
        "branch": branch, "commit": commit,
        "branch_matches": expected_branch is None or branch == expected_branch,
        "commit_matches": expected_commit is None or commit == expected_commit,
    }
    blocked = []
    if not checks["config_exists"]: blocked.append("missing model config")
    if not checks["freeze_exists"]: blocked.append("freeze directory missing")
    if not checks["hardware_snapshot_exists"]: blocked.append("hardware snapshot unavailable")
    if not checks["service_gate_exists"] or not checks["real_repair_allowed"]:
        blocked.append("generation recovery gate closed")
    if not checks["branch_matches"] or not checks["commit_matches"]:
        blocked.append("branch/commit does not match frozen expectation")
    return {"kind": "repair-resume-dry-run", "network_called": False,
            "device_runs": 0, "model_requests": 0, "compile_started": False,
            "checks": checks, "blocked": bool(blocked), "blocked_reasons": blocked,
            "files_to_check": [str(config), str(freeze), str(hardware), str(service_gate)],
            "next_action": "blocked; wait for complete generation_response_v1 receipt" if blocked else "human review required before request"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument("--service-gate", type=Path, required=True)
    parser.add_argument("--expected-branch")
    parser.add_argument("--expected-commit")
    args = parser.parse_args()
    print(json.dumps(dry_run(config=args.config.resolve(), freeze=args.freeze.resolve(),
                             hardware=args.hardware.resolve(), service_gate=args.service_gate.resolve(),
                             expected_branch=args.expected_branch, expected_commit=args.expected_commit),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
