# DEPRECATED: Legacy pre-v7 HIP campaign entrypoint.
# Active mainline entrypoint is `agent/hip_skeleton_agent.py` (HIP-Forge v7/v8).
# Retained strictly for historical test compatibility; DO NOT use for formal freeze runs.
"""Unified generation-to-HIP campaign entry point.

The first model round creates candidate_0 through the normal source-generation
contract.  The existing HIP campaign then consumes that candidate through an
isolated G0 archive, so generation and HIP optimization share one run lineage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any, Mapping

from runner.contract import ROOT, report_run_id


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_g0_archive(
    candidate_id: str,
    task_key: str,
    out_dir: Path,
    *,
    candidate_store: Any | None = None,
) -> tuple[Path, str]:
    """Package a generated CandidateStore bundle as an isolated HIP G0 archive."""
    from optimization.candidates import CandidateStore

    store = candidate_store if candidate_store is not None else CandidateStore()
    candidate = store.load(candidate_id)
    if candidate.manifest.get("task_key") != task_key:
        raise ValueError(
            f"generated candidate task mismatch: {candidate.manifest.get('task_key')!r} != {task_key!r}"
        )
    entry = str(candidate.manifest["entry"])
    if entry != "generated.py":
        raise ValueError(f"integrated campaign requires generated.py entry, got {entry!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    stage = out_dir / f"{task_key}-{candidate_id}-archive"
    if stage.exists():
        import shutil

        shutil.rmtree(stage)
    source_root = stage / "results" / "source_candidates" / candidate_id
    (source_root / "source").mkdir(parents=True)
    (source_root / "source" / entry).write_bytes((candidate.directory / "source" / entry).read_bytes())
    (source_root / "manifest.json").write_bytes((candidate.directory / "manifest.json").read_bytes())
    release_dir = stage / "results" / "body-acceptance"
    release_dir.mkdir(parents=True)
    release = {
        "schema_version": "integrated-campaign-g0-v1",
        "tasks": {
            task_key: {
                "g0": candidate_id,
                "source_origin": "integrated_generation_mode",
                "candidate_manifest_sha256": candidate.manifest_sha256,
            }
        },
    }
    (release_dir / "release.json").write_text(
        json.dumps(release, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    archive = out_dir / f"{task_key}-{candidate_id}-g0.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in stage.rglob("*"):
            if path.is_file():
                tar.add(path, arcname=path.relative_to(stage).as_posix())
    return archive, _sha256(archive)


def _write_manifest(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(data), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _geomean(values: list[float]) -> float | None:
    if not values or any(value <= 0 for value in values):
        return None
    product = 1.0
    for value in values:
        product *= value
    return product ** (1.0 / len(values))


def _wall_speedups(receipt: Path) -> dict[str, float]:
    data = json.loads(receipt.read_text(encoding="utf-8"))
    report_path = Path(data["report_path"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        str(row["shape_id"]): float(row["wall_speedup"])
        for row in report.get("timing", {}).get("shapes", [])
        if row.get("wall_speedup") is not None
    }


def summarize_hip_output(hip_dir: Path) -> dict[str, Any]:
    """Summarize a completed HIP campaign without rerunning any measurements."""
    trajectory_path = hip_dir / "trajectory.json"
    audit_path = hip_dir / "audit_report.json"
    trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    final_receipt = hip_dir / "final-full-eval" / "eval_receipt.json"
    g0_receipt = hip_dir / "round-0-baseline-eval" / "eval_receipt.json"
    final_vs_reference = _wall_speedups(final_receipt)
    g0_vs_reference = _wall_speedups(g0_receipt)
    final_vs_g0 = {
        shape_id: final_vs_reference[shape_id] / g0_vs_reference[shape_id]
        for shape_id in sorted(final_vs_reference.keys() & g0_vs_reference.keys())
        if g0_vs_reference[shape_id] > 0
    }
    return {
        "audit_passed": bool(audit.get("passed")),
        "final_candidate_id": trajectory.get("final_candidate_id"),
        "promoted_regimes": list(audit.get("promoted_regimes", [])),
        "formal_performance_eligible": False,
        "shapes": {
            shape_id: {
                "vs_reference_speedup": round(final_vs_reference[shape_id], 6),
                "g0_vs_reference_speedup": round(g0_vs_reference[shape_id], 6),
                "vs_g0_speedup": round(final_vs_g0[shape_id], 6),
            }
            for shape_id in sorted(final_vs_g0)
        },
        "geomean_vs_reference": _geomean(list(final_vs_reference.values())),
        "geomean_g0_vs_reference": _geomean(list(g0_vs_reference.values())),
        "geomean_vs_g0": _geomean(list(final_vs_g0.values())),
        "final_eval_receipt": str(final_receipt),
        "g0_eval_receipt": str(g0_receipt),
    }


def _run_generation(args: argparse.Namespace, generation: Any) -> dict[str, Any]:
    """Start a fresh generation or continue an explicitly supplied run."""
    if args.generation_run_id:
        run_dir = generation.RUNS / report_run_id(args.generation_run_id)
        state_path = run_dir / "generation.json"
        if state_path.is_file():
            state = generation.read(state_path)
            if state.get("status") == "provisional_pass":
                return state
            if state.get("status") in {
                "validation_unknown", "heldout_fail", "model_result_unknown", "report_pending",
            }:
                return state
            return generation.resume(args.generation_run_id)
    return generation.run_bounded(
        args.task,
        budget=args.generation_budget,
        config_path=args.generation_config,
        run_id=args.generation_run_id,
    )


def run_integrated(args: argparse.Namespace) -> int:
    from agent import generation
    from optimization.hip_live_runner import admit_bw1000_compute_card

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_card, bound_env = admit_bw1000_compute_card(
        out_dir / "device-selection.json",
        preferred_card=args.card,
        min_free_gib=args.min_free_gib,
        max_busy=args.max_busy,
    )
    os.environ.update({str(k): str(v) for k, v in bound_env.items()})
    os.environ["HLK_ISOLATION_MODE"] = str(args.isolation_mode)

    generation_state = _run_generation(args, generation)
    manifest: dict[str, Any] = {
        "schema_version": "integrated-campaign-v1",
        "task_key": args.task,
        "generation_run_id": generation_state.get("id"),
        "generation_status": generation_state.get("status"),
        "generation_candidate_id": generation_state.get("candidate"),
        "generation_config": str(args.generation_config),
        "device": dict(selected_card),
        "isolation_mode": args.isolation_mode,
        "optimization_out": str(out_dir),
    }
    _write_manifest(out_dir / "integrated_manifest.json", manifest)
    if generation_state.get("status") != "provisional_pass" or not generation_state.get("candidate"):
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 2

    # Contract-source generation requires the independent direct-call and
    # held-out validation receipt before its source can become HIP G0.  This
    # prevents a provisional compile-only candidate or an unknown host-fallback
    # validation from entering the optimization campaign.
    try:
        delivery = generation.deliver(str(generation_state["id"]))
    except Exception as error:
        manifest.update(
            generation_status="validation_unknown",
            generation_delivery_error=f"{type(error).__name__}: {error}",
        )
        _write_manifest(out_dir / "integrated_manifest.json", manifest)
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 2
    manifest["generation_delivery"] = delivery
    _write_manifest(out_dir / "integrated_manifest.json", manifest)

    model_config = json.loads(Path(args.model_config).read_text(encoding="utf-8"))
    model_settings = model_config.get("model", model_config)
    if (model_settings.get("requires_openai_auth")
            and not model_settings.get("experimental_bearer_token")
            and not os.environ.get("OPENAI_API_KEY")):
        manifest.update(
            hip_optimization_status="blocked_before_dispatch",
            hip_optimization_error="OPENAI_API_KEY is required by the selected Responses model configuration",
        )
        _write_manifest(out_dir / "integrated_manifest.json", manifest)
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 2

    if args.archive_path:
        archive = Path(args.archive_path).resolve()
        if not archive.is_file():
            raise FileNotFoundError(f"integrated G0 archive does not exist: {archive}")
        archive_sha256 = _sha256(archive)
    else:
        archive, archive_sha256 = create_g0_archive(
            str(generation_state["candidate"]), args.task, out_dir / "generated_g0_archive"
        )
    os.environ["HLK_G0_ARCHIVE_SHA256"] = archive_sha256
    manifest.update({"g0_archive": str(archive), "g0_archive_sha256": archive_sha256})
    _write_manifest(out_dir / "integrated_manifest.json", manifest)

    command = [
        sys.executable,
        "-m",
        "agent.hip_campaign",
        "run",
        "--task",
        args.task,
        "--arm",
        args.arm,
        "--rounds",
        str(args.rounds),
        "--max-repairs",
        str(args.max_repairs),
        "--out",
        str(out_dir / "hip_optimization"),
        "--card",
        str(selected_card["runtime_index"]),
        "--min-free-gib",
        str(args.min_free_gib),
        "--max-busy",
        str(args.max_busy),
        "--model-config",
        str(args.model_config),
        "--archive-path",
        str(archive),
        "--lock-target-regime",
        "--patch-first-coder",
    ]
    if args.shape_spec:
        command.extend(["--shape-spec", str(args.shape_spec)])
    if args.enforce_measurement_policy:
        command.append("--enforce-measurement-policy")
    if args.model_url:
        command.extend(["--model-url", args.model_url])

    log_path = out_dir / "hip_optimization.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(command, cwd=str(ROOT), env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT)
    manifest["hip_optimization_returncode"] = process.returncode
    manifest["hip_optimization_log"] = str(log_path)
    hip_dir = out_dir / "hip_optimization"
    if process.returncode == 0 and (hip_dir / "trajectory.json").is_file() and (hip_dir / "audit_report.json").is_file():
        try:
            manifest["hip_summary"] = summarize_hip_output(hip_dir)
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            manifest["hip_summary_error"] = f"{type(error).__name__}: {error}"
    _write_manifest(out_dir / "integrated_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return process.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Integrated generation and HIP optimization campaign")
    parser.add_argument("--task", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--generation-config", default="configs/source_generation_contract.json")
    parser.add_argument("--generation-budget", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--generation-run-id", default=None)
    parser.add_argument("--archive-path", default=None,
                        help="Reuse a previously verified generated G0 archive for another HIP search.")
    parser.add_argument("--model-config", default="configs/source_optimization_openai_responses.json")
    parser.add_argument("--model-url", default="")
    parser.add_argument("--arm", default="single_agent")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--max-repairs", type=int, default=1)
    parser.add_argument("--card", type=int, default=4)
    parser.add_argument("--min-free-gib", type=int, default=8)
    parser.add_argument("--max-busy", type=int, default=10)
    parser.add_argument("--shape-spec", default=None)
    parser.add_argument("--isolation-mode", choices=("host", "container"), default="host")
    parser.add_argument("--enforce-measurement-policy", action="store_true")
    # These options are accepted for reproducible command lines.  The
    # integrated path intentionally keeps both safeguards enabled.
    parser.add_argument("--patch-first-coder", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--lock-target-regime", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    return run_integrated(args)


if __name__ == "__main__":
    raise SystemExit(main())
