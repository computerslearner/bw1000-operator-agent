# DEPRECATED: Legacy pre-v7 HIP campaign entrypoint.
# Active mainline entrypoint is `agent/hip_skeleton_agent.py` (HIP-Forge v7/v8).
# Retained strictly for historical test compatibility; DO NOT use for formal freeze runs.
"""Multi-shape native HIP optimization campaign controller and CLI."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from agent.hip_roles import (
    ARMS,
    CODER_SCHEMA,
    CODER_PATCH_SCHEMA,
    CODER_SYSTEM,
    DEBUGGER_SCHEMA,
    DEBUGGER_SYSTEM,
    JUDGE_SCHEMA,
    JUDGE_SYSTEM,
    SINGLE_AGENT_SCHEMA,
    SINGLE_AGENT_SYSTEM,
    RoleDispatcher,
    build_coder_payload,
    build_debugger_payload,
    build_judge_payload,
    build_single_agent_payload,
)
from optimization.candidates import CandidateStore, apply_diff, read_tree
from optimization.hip_compiler import HIPCompilerBackend, MockHipccBackend, export_portfolio_device_package, make_synthetic_amdgpu_elf
from optimization.hip_isa_pmc import build_parent_candidate_diff
from optimization.hip_multishape import (
    HIPLaunchSpec,
    HIPRegimeVariant,
    MultiShapePortfolio,
    load_hip_regime_config,
    partition_task_shapes,
    register_portfolio_bundle,
    synthesize_candidate_files,
    validate_custom_split,
)
from optimization.hip_multishape_gate import evaluate_multishape_candidate
from optimization.hip_seed_extractor import (
    DEFAULT_FREEZE_ARCHIVE,
    build_task_abi_contract,
    extract_live_g0_hip_artifacts,
    initialize_portfolio_from_frozen_g0,
)
from optimization.hip_verifier import preflight_hip_variant
from optimization.shape_registry import load_shape_spec, task_shapes
from optimization.hip_patch_normalizer import normalize_feedback_patch


# TileLang/HIP emitters commonly place ``__launch_bounds__(...)`` between
# ``__global__`` and the entry symbol.  Keep the matcher strict about the
# kernel declaration while accepting that legal attribute so transport-level
# symbol repair does not reject an otherwise valid model source.
_KERNEL_ENTRY = re.compile(
    r'(?:extern\s+"C"\s+)?__global__\s+'
    r'(?:__launch_bounds__\s*\([^)]*\)\s*)?void\s+'
    r'(?:__launch_bounds__\s*\([^)]*\)\s*)?'
    r'([A-Za-z_]\w*)\s*\(',
    re.MULTILINE,
)


def _rewrite_full_source_parent_symbol(
    proposal: Mapping[str, Any],
    parent_source: str,
) -> dict[str, Any]:
    """Repair only a full-source model's kernel name drift.

    Single-agent replies often preserve the whole ABI and body but invent a
    fresh symbol from the primitive name.  Renaming that declaration back to
    the frozen parent entry is a semantics-preserving transport repair.  Gate
    0 still validates the complete ABI and source afterward.  Patch-first
    replies intentionally do not use this repair because their diff must apply
    literally to the parent.
    """
    value = dict(proposal)
    parent_match = _KERNEL_ENTRY.search(parent_source)
    source = value.get("hip_source")
    child_match = _KERNEL_ENTRY.search(source) if isinstance(source, str) else None
    if not parent_match or not child_match:
        return value
    parent_symbol = parent_match.group(1)
    child_symbol = child_match.group(1)
    if parent_symbol == child_symbol:
        return value
    start, end = child_match.span(1)
    value["hip_source"] = source[:start] + parent_symbol + source[end:]
    value["symbol"] = parent_symbol
    launch = value.get("launch_spec")
    if isinstance(launch, Mapping):
        launch_copy = dict(launch)
        launch_copy["symbol"] = parent_symbol
        value["launch_spec"] = launch_copy
    value["parent_symbol_rewrite"] = {
        "from": child_symbol,
        "to": parent_symbol,
        "reason": "single-agent full-source entry symbol drift",
    }
    return value


def _materialize_coder_proposal(
    proposal: Mapping[str, Any],
    *,
    parent_source: str,
    patch_first: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Turn a Coder reply into one source and enforce parent/ABI boundaries.

    In patch-first mode the model never gets to replace the source wholesale.
    The diff is normalized only for transport damage, applied to a temporary
    one-file tree, and then checked against the declared kernel symbol.
    """
    value = dict(proposal)
    parent_hash = hashlib.sha256(parent_source.encode("utf-8")).hexdigest()
    declared_base = value.get("base_source_sha256")
    if patch_first and declared_base != parent_hash:
        raise ValueError("CODER_PARENT_HASH_MISMATCH")

    normalization: dict[str, Any] | None = None
    if patch_first:
        raw_patch = value.get("patch")
        if isinstance(raw_patch, list) and all(isinstance(line, str) for line in raw_patch):
            raw_patch = "\n".join(raw_patch)
        if not isinstance(raw_patch, str) or not raw_patch.strip():
            raise ValueError("CODER_PATCH_MISSING")
        normalized = normalize_feedback_patch(raw_patch)
        patch_bytes = normalized.patch.encode("utf-8")
        from optimization.hip_transforms import validate_patch_scope

        patch_lines = normalized.patch.splitlines()
        invalid_prefix = [
            line for line in patch_lines
            if line
            and not line.startswith(("--- ", "+++ ", "@@ ", " ", "+", "-"))
        ]
        if invalid_prefix:
            raise ValueError("CODER_PATCH_LINE_PREFIX")
        if (
            "--- a/kernel.hip" not in patch_lines
            or "+++ b/kernel.hip" not in patch_lines
            or not any(line.startswith("@@ ") for line in patch_lines)
            or not any(
                line.startswith(("+", "-"))
                and not line.startswith(("+++", "---"))
                for line in patch_lines
            )
        ):
            raise ValueError("CODER_PATCH_INCOMPLETE")
        validate_patch_scope(patch_bytes)
        with tempfile.TemporaryDirectory(prefix="hip-coder-patch-") as tmp:
            root = Path(tmp)
            (root / "kernel.hip").write_text(parent_source, encoding="utf-8", newline="\n")
            apply_diff(root, patch_bytes)
            files = read_tree(root)
            if set(files) != {"kernel.hip"}:
                raise ValueError("CODER_PATCH_SCOPE")
            value["hip_source"] = files["kernel.hip"].decode("utf-8")
        normalization = normalized.to_dict()

    source = value.get("hip_source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("CODER_SOURCE_MISSING")
    launch = value.get("launch_spec")
    symbol = value.get("symbol")
    launch_symbol = launch.get("symbol") if isinstance(launch, Mapping) else None
    match = _KERNEL_ENTRY.search(source)
    if not isinstance(symbol, str) or not symbol or symbol != launch_symbol or not match:
        raise ValueError("CODER_KERNEL_SYMBOL_MISMATCH")
    if match.group(1) != symbol:
        raise ValueError("CODER_KERNEL_SYMBOL_MISMATCH")
    parent_match = _KERNEL_ENTRY.search(parent_source)
    if parent_match and match.group(1) != parent_match.group(1):
        raise ValueError("CODER_PARENT_KERNEL_SYMBOL_CHANGED")
    value["base_source_sha256"] = parent_hash
    if normalization is not None:
        value["patch_normalization"] = normalization
    return value, normalization


def _write_json(path: Path, data: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


class EvaluatorBackend(Protocol):
    def evaluate_all_shapes(
        self,
        candidate_id: str,
        device_package: Mapping[str, Any],
        work_dir: Path,
    ) -> dict[str, Any]: ...

    def compare_five_windows(
        self,
        parent_id: str,
        candidate_id: str,
        target_shape_ids: Sequence[str],
        work_dir: Path,
    ) -> list[dict[str, Any]]: ...

    def collect_triple_pmc(
        self,
        candidate_id: str,
        anchor_shape_id: str,
        work_dir: Path,
    ) -> dict[str, Any] | None: ...


class SimulatedEvaluatorBackend:
    """Deterministic offline evaluator for full-loop campaign testing without a BW1000 GPU."""

    def __init__(
        self,
        *,
        correctness_overrides: Mapping[str, dict[str, Any]] | None = None,
        speedups_by_call: Sequence[Mapping[str, float]] = (),
        pmc_by_call: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        self.correctness_overrides = dict(correctness_overrides or {})
        self._speedups = [dict(s) for s in speedups_by_call]
        self._pmcs = [dict(p) for p in pmc_by_call]
        self.eval_count = 0
        self.compare_count = 0

    def evaluate_all_shapes(
        self,
        candidate_id: str,
        device_package: Mapping[str, Any],
        work_dir: Path,
    ) -> dict[str, Any]:
        self.eval_count += 1
        key = f"eval-{self.eval_count}"
        if key in self.correctness_overrides:
            return dict(self.correctness_overrides[key])
        cases = [
            {"case_id": f"{k}_uniform", "shape_id": k, "status": "provisional_pass"}
            for k in device_package.get("cases", {})
        ]
        return {
            "status": "provisional_pass",
            "source_candidate_id": candidate_id,
            "correctness": {"cases": cases},
        }

    def compare_five_windows(
        self,
        parent_id: str,
        candidate_id: str,
        target_shape_ids: Sequence[str],
        work_dir: Path,
    ) -> list[dict[str, Any]]:
        self.compare_count += 1
        speed_map = self._speedups.pop(0) if self._speedups else {sid: 1.15 for sid in target_shape_ids}
        labels = ("control-1", "control-2", "screen", "confirm-1", "confirm-2")
        runs: list[dict[str, Any]] = []
        for idx, label in enumerate(labels):
            is_aa = idx < 2
            shapes_summary = {}
            for sid in target_shape_ids:
                sp = 1.002 if is_aa else float(speed_map.get(sid, 1.0))
                shapes_summary[sid] = {
                    "speedup": sp,
                    "reference": {"relative_iqr": 0.015, "median_us": 100.0},
                    "candidate": {"relative_iqr": 0.015, "median_us": round(100.0 / max(1e-6, sp), 3)},
                }
            tag = f"{parent_id}:{candidate_id}:{self.compare_count}:{label}".encode("utf-8")
            runs.append({
                "label": label,
                "report": {"sha256": hashlib.sha256(tag).hexdigest()},
                "summary": {"shapes": shapes_summary},
            })
        return runs

    def collect_triple_pmc(
        self,
        candidate_id: str,
        anchor_shape_id: str,
        work_dir: Path,
    ) -> dict[str, Any] | None:
        if self._pmcs:
            return self._pmcs.pop(0)
        return {
            "kernels": [{
                "kernel_name": f"sim_{candidate_id[:8]}",
                "kernel_time_us": 82.0,
                "grid_blocks": 128,
                "workgroup_size": 256,
                "l1_active_pct": 62.5,
                "l1_stall_pct": 14.0,
                "l2_hit_pct": 78.4,
                "l2_read_kb": 1024.0,
                "l2_read_amplification": 1.15,
                "l2_write_kb": 128.0,
                "l2_write_amplification": 1.0,
            }],
            "dynamic_unknown": {
                "measured_occupancy": None,
                "measured_dram_bytes": None,
                "per_reason_stall_breakdown": None,
            },
        }


def _default_cases_from_shapes(abi, shapes: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {}
    for row in shapes:
        dims = [int(v) for v in row["values"]]
        key = "x".join(str(v) for v in dims)
        io = [[dims, arg.dtype] for arg in abi.args]
        cases[key] = {"key": key, "shape_id": row["shape_id"], "shape": dims, "io": io}
    return cases


def _default_g0_graphs(cases: Mapping[str, Mapping[str, Any]], g0_id: str) -> dict[str, dict[str, Any]]:
    import base64

    graphs: dict[str, dict[str, Any]] = {}
    for key, row in cases.items():
        elf = make_synthetic_amdgpu_elf(f"g0:{g0_id}:{key}".encode("utf-8"))
        graphs[key] = {
            "binaries": [base64.b64encode(elf).decode("ascii")],
            "calls": [{
                "binary": 0,
                "symbol": "g0_frozen_kernel",
                "args": list(range(len(row["io"]))),
                "grid": [16, 1, 1],
                "block": [128, 1, 1],
                "shared": 0,
            }],
            "workspace": [],
        }
    return graphs


def _build_scoreboard(
    portfolio: MultiShapePortfolio,
    grouped: Mapping[str, Sequence[Mapping[str, Any]]],
    initial_metrics: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    board: dict[str, Any] = {}
    for rid, rows in grouped.items():
        var = portfolio.variants.get(rid)
        board[rid] = {
            "regime_id": rid,
            "skip_default_search": bool(rows[0].get("skip_default_search", False)),
            "bottleneck_prior": rows[0].get("bottleneck_prior", ""),
            "variant_source": "G0" if var is None else f"hip_round_{var.round_index}:{var.primitive_id}",
            "shapes": [
                {
                    "shape_id": r["shape_id"],
                    "values": r["values"],
                    **(dict(initial_metrics[r["shape_id"]]) if initial_metrics and r["shape_id"] in initial_metrics else {}),
                }
                for r in rows
            ],
        }
    return board


def _select_controller_target_regime(
    scoreboard: Mapping[str, Mapping[str, Any]],
    history: Sequence[Mapping[str, Any]] = (),
) -> str | None:
    """Choose one registered regime before the model is called.

    The old campaign let the Judge select both the target and the mechanism.
    That made an invalid or broad target a model-format failure.  This helper
    locks only the target regime.  The model still decides the mechanism and
    can stop when the evidence is insufficient.

    A regime that failed Gate 0/1/2 in the immediately preceding round is
    retried first so that the repair evidence is not discarded.  Otherwise the
    controller prioritizes the lowest observed PyTorch speedup, then the
    slowest measured complete call, and finally an unmeasured regime in stable
    identifier order.
    """
    if not scoreboard:
        return None
    if history:
        previous = history[-1]
        # A validated Gate-3 split creates a new child portfolio entry.  Keep
        # refining that child before moving on to unrelated G0 regimes.  The
        # parent regime remains the safe fallback for the complementary
        # geometry, so this preference cannot widen the candidate scope.
        applied_split = previous.get("split_applied")
        if isinstance(applied_split, Mapping):
            child_regime = applied_split.get("child_regime")
            if child_regime in scoreboard:
                return str(child_regime)
        previous_target = previous.get("target_regime_id")
        if previous_target in scoreboard and str(previous.get("gate_outcome", "")).startswith("gate"):
            return str(previous_target)

        # Once a regime has produced a complete Gate 3 decision, move on to a
        # regime that is still backed by frozen G0.  This makes a bounded run
        # build a real multi-shape portfolio instead of spending every round
        # polishing the first successful regime whose absolute PT ratio is
        # close to 1.5x.
        untouched = [
            (rid, row)
            for rid, row in scoreboard.items()
            if str(row.get("variant_source", "G0")) == "G0"
        ]
        if untouched:
            entries = untouched
        else:
            entries = list(scoreboard.items())
    else:
        entries = list(scoreboard.items())
    # `skip_default_search` is a prior about dispatch overhead, not a license
    # to exclude a shape that is below the thesis target.  Short/decode
    # regimes are admitted whenever any registered shape is measured below
    # 1.5x, so the controller can search a low-overhead kernel for that regime.
    active = []
    for rid, row in entries:
        shapes = row.get("shapes", ())
        below_target = any(
            not isinstance(shape, Mapping)
            or not isinstance(shape.get("vs_pytorch_speedup"), (int, float))
            or float(shape["vs_pytorch_speedup"]) < 1.5
            for shape in shapes
        )
        if not bool(row.get("skip_default_search", False)) or below_target:
            active.append((rid, row))
    if active:
        entries = active

    def rank(item: tuple[str, Mapping[str, Any]]) -> tuple[int, float, float, str]:
        rid, row = item
        shapes = row.get("shapes", ())
        speedups = [
            float(shape["vs_pytorch_speedup"])
            for shape in shapes
            if isinstance(shape, Mapping)
            and isinstance(shape.get("vs_pytorch_speedup"), (int, float))
        ]
        if speedups:
            return (0, min(speedups), -max(speedups), str(rid))
        medians = [
            float(shape["current_median_us"])
            for shape in shapes
            if isinstance(shape, Mapping)
            and isinstance(shape.get("current_median_us"), (int, float))
        ]
        if medians:
            return (1, -max(medians), 0.0, str(rid))
        return (2, 0.0, 0.0, str(rid))

    return min(entries, key=rank)[0]


def _flatten_observed_keys(value: Any, prefix: str = "") -> set[str]:
    """Collect leaf paths with non-null values from a measurement record."""
    observed: set[str] = set()
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            observed.update(_flatten_observed_keys(item, child))
    elif value not in (None, "", "unknown"):
        observed.add(prefix)
    return observed


def _build_measurement_policy(
    *,
    isa_report: Mapping[str, Any] | None,
    pmc_diff: Mapping[str, Any] | None,
    enforce: bool,
    arm: str = "full_isa_pmc",
) -> dict[str, Any]:
    """Describe what the current round can and cannot claim as measured."""
    # Ablation arms must not receive names that reveal hidden hardware
    # channels.  Keep the policy itself visible while preserving the existing
    # fail-closed anti-leakage contract.
    if arm == "blind_hip":
        return {
            "unknown_fields": ["hardware_metrics_hidden"],
            "observed_fields": [],
            "model_must_label_hypotheses": True,
            "patch_requires_required_measurements": False,
            "unknown_fields_are_not_evidence": True,
        }
    if arm == "wall_only":
        return {
            "unknown_fields": ["hardware_counters_hidden"],
            "observed_fields": ["complete_call_timing"],
            "model_must_label_hypotheses": True,
            "patch_requires_required_measurements": False,
            "unknown_fields_are_not_evidence": True,
        }
    observed = _flatten_observed_keys(isa_report or {}) | _flatten_observed_keys(pmc_diff or {})
    expected = {
        "static_mmac_instructions",
        "vgpr_per_thread",
        "lds_bytes",
        "grid_blocks",
        "cu_busy_percent",
        "occupancy",
        "dram_bandwidth_utilization",
        "mmac_utilization",
        "stall_reason",
        "lds_bank_conflicts",
        "global_load_dwordx4_ratio",
        "global_store_dwordx4_ratio",
        "l2_hit_pct",
        "l2_read_amplification",
    }
    unknown = sorted(name for name in expected if not any(path.endswith(name) for path in observed))
    return {
        "unknown_fields": unknown,
        "observed_fields": sorted(observed),
        "model_must_label_hypotheses": True,
        "patch_requires_required_measurements": bool(enforce),
        "unknown_fields_are_not_evidence": True,
    }


_PRIMITIVE_REQUIRED_MEASUREMENTS: dict[str, tuple[str, ...]] = {
    "mmac_f16_in_f32_acc_dual_round_epilogue": ("static_mmac_instructions",),
    "lds_pad_b128_double_buffer": ("vgpr_per_thread", "lds_bytes"),
    "l2_tile_swizzle_group": ("l2_hit_pct", "l2_read_amplification"),
    "interior_fast_fringe_clamped_mmac": ("global_load_dwordx4_ratio",),
    "vec128_uint4_main_scalar_tail": ("global_load_dwordx4_ratio",),
    "multi_row_wave_group": ("cu_busy_percent", "grid_blocks"),
    "wave64_shfl_xor_tree_reduce": ("stall_reason",),
}


def _missing_required_measurements(
    primitive_id: str,
    policy: Mapping[str, Any],
) -> list[str]:
    required = _PRIMITIVE_REQUIRED_MEASUREMENTS.get(str(primitive_id), ())
    unknown = {str(item) for item in policy.get("unknown_fields", ())}
    return [item for item in required if item in unknown]


def _failure_history_fields(failure: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep compact Gate 0/1/2 feedback for the next model turn."""
    if not failure:
        return {}
    stage = str(failure.get("stage", "unknown"))
    errors = failure.get("errors")
    if isinstance(errors, Sequence) and not isinstance(errors, (str, bytes, bytearray)):
        codes = [str(row.get("code")) for row in errors if isinstance(row, Mapping) and row.get("code")]
        messages = [str(row.get("message")) for row in errors if isinstance(row, Mapping) and row.get("message")]
    else:
        codes = []
        messages = []
    summary = failure.get("error") or failure.get("report") or messages[:3]
    if isinstance(summary, Mapping):
        summary = json.dumps(summary, ensure_ascii=False, sort_keys=True)[:600]
    elif isinstance(summary, list):
        summary = "; ".join(str(item) for item in summary[:3])[:600]
    else:
        summary = str(summary)[:600]
    remediation_parts: list[str] = []
    if "UNKNOWN_REGIME" in codes or stage == "invalid_target_regime":
        remediation_parts.append("Choose exactly one registered regime_id from the scoreboard. Do not use all or ALL.")
    if "PREDEFINED_HELPER_REDEFINED" in codes:
        remediation_parts.append("Remove every definition of hlk_* helpers and typedefs from hip_source. The preamble already defines them; call the helpers directly.")
    if "MMAC_RESULT_DISCARDED" in codes:
        remediation_parts.append("The MMAC return value is being accumulated into a separate scalar array. Replace that path with the verified vc tile accumulator, assign vc = hlk_mmac_f32_16x16x16_f16(va,vb,vc), and write vc.x/y/z/w through hlk_mmac_c_row/hlk_mmac_c_col. Remove any complete-K scalar fallback loop.")
    if "CUDA_SHFL_SYNC_FORBIDDEN" in codes:
        remediation_parts.append("Remove CUDA __shfl_*_sync calls. On gfx936 use hlk_wave64_sum_f32/hlk_wave64_max_f32 or HIP __shfl_xor(value, offset, 64) with Wave64 offsets.")
    if "MISSING_KERNEL_SYMBOL" in codes or "MISSING_SHAPE_MACROS" in codes or "SINGLE_SHAPE_HARDCODED_DIMENSION" in codes:
        remediation_parts.append("Make launch_spec.symbol exactly equal to the extern C kernel entry name in hip_source, and use HIP_DIM_* or HIP_NUMEL macros instead of hardcoded shape constants.")
    if "INVALID_LAUNCH_SPEC" in codes and "Div" in str(summary):
        remediation_parts.append("Replace every division operator in grid_expr with ceildiv(numerator,denominator), using only registered axis names.")
    if "INVALID_LAUNCH_SPEC" in codes and "comma" in str(summary).lower():
        remediation_parts.append("Return grid_expr as exactly three separate strings in a JSON array. Do not put commas or tuple syntax inside an expression string.")
    if "HIP_BLOCK_THREADS" in str(summary):
        remediation_parts.append("HIP_BLOCK_THREADS is not a predefined macro. Use the literal block size from launch_spec in source arrays and loops, or use a fixed Wave64-safe size such as 256.")
    if "half.h" in str(summary) or "hlk/hlk.h" in str(summary):
        remediation_parts.append("Do not include unavailable CUDA or external half headers. Use the auto-injected HIP preamble and its __half/hlk_* helpers only.")
    if stage == "gate1_compile" and "hlk_block_sum_f32" in str(summary):
        remediation_parts.append("Call hlk_block_sum_f32(value, smem_wave) with the required shared-memory argument.")
    if stage == "gate2_correctness":
        remediation_parts.append("Preserve the full reduction domain and one output per row. Check row/column indexing and bounds before changing vector width or launch geometry.")
        summary_lower = str(summary).lower()
        if "nonfinite_output" in summary_lower or "nan" in summary_lower or "inf" in summary_lower:
            remediation_parts.append(
                "Non-finite output means the proposed vector path is unsafe. Do not reinterpret an unproven pointer as uint4/float4 or read past an aligned prefix. Initialize every accumulator, guard every vector and scalar tail load, and keep a scalar or half2 fallback for rows whose base or tail is not provably aligned. A compileable vector load is not sufficient until all registered shapes produce finite output."
            )
        if "absolute_error" in summary_lower or "first_violation" in summary_lower:
            remediation_parts.append(
                "The strict FP32 reduction tolerance was exceeded by a small amount. Vectorizing or changing the tree can reorder additions, so preserve the reference accumulation order for the affected regime, or use a numerically stable compensated path whose result is checked against the same contract. Do not hide the error by loosening atol/rtol, and keep the G0 fallback if the faster order cannot satisfy correctness."
            )
    remediation = " ".join(remediation_parts)
    return {
        "failure_stage": stage,
        "failure_codes": codes[:8],
        "failure_summary": summary,
        "failure_remediation": remediation,
    }


def _verified_mmac_variant_from_parent(
    task_key: str,
    regime_id: str,
    parent_source: str,
) -> tuple[str, dict[str, Any], str] | None:
    """Materialize the measured gfx936 skeleton after a failed model draft.

    The model request and its original source remain in the round receipt. This
    path is an auditable repair that preserves the live model's chosen regime,
    while preventing a known MMAC dataflow bug from consuming another GPU
    correctness run.
    """
    if task_key not in ("matmul_v1", "matmul_bias_silu_v1"):
        return None
    try:
        from agent.hip_roles import _verified_mmac_knobs
        from optimization.hip_gfx936_library import make_mmac_gemm_v2_hip

        prior = _verified_mmac_knobs(task_key, regime_id)
        if prior is None:
            return None
        # Reuse the campaign-wide entry matcher.  A source may place
        # ``__launch_bounds__`` before or after ``void``.  The former local
        # regex captured the attribute name itself when it appeared after
        # ``void``, producing a duplicate ``__launch_bounds__`` declaration in
        # the repaired skeleton.
        match = _KERNEL_ENTRY.search(parent_source)
        if match:
            symbol = match.group(1)
        else:
            # Some frozen G0 anchors are TileLang Python wrappers rather than
            # the extracted HIP body.  Keep the task's verified ABI entry
            # symbol as a deterministic fallback so a post-failure skeleton
            # can still be materialized on the first regime attempt.
            symbol = {
                "matmul_v1": "matmul_fp16_kernel",
                "matmul_bias_silu_v1": "matmul_bias_silu_fp16_kernel",
            }.get(task_key)
            if not symbol:
                return None
        knobs = dict(prior["knobs"])
        knobs["symbol"] = symbol
        if task_key == "matmul_bias_silu_v1":
            # The fused FP16 output contract is stricter than the plain
            # MatMul contract.  On BW1000 the f16-input/f16-accumulator
            # skeleton can pass ordinary cases yet fail the uniform stress
            # cases through a second rounding step.  Keep f16 for the tiny
            # and irregular families where the tested path is safe, and use
            # f32 MMAC for the throughput-oriented families.
            if not (str(regime_id).startswith("small_decode") or str(regime_id).startswith("irregular_tail")):
                knobs["precision"] = "f32_mmac"
                knobs["b_layout"] = "transposed_vec2"
                knobs["bm"] = 128
                knobs["bn"] = 64
                knobs["bk"] = 32
                knobs["pad_a"] = 2
                knobs["pad_b"] = 2
                knobs["wn"] = 4
            knobs["fused_epilogue"] = "bias_silu_dual_round"
        generated = make_mmac_gemm_v2_hip(**knobs)
        # The compact fused generator can place an unroll pragma immediately
        # after a statement on the same line.  Clang rejects that spelling on
        # gfx936.  Removing only the directive preserves the generated data
        # flow and keeps the repair source compileable.
        repaired_source = generated.hip_source.replace("#pragma unroll", "")
        # The compiler injects the ABI/helper preamble for every shape.  A
        # portfolio variant therefore stores only the generated kernel source,
        # exactly like the normal candidate path.
        return repaired_source, generated.launch_spec.to_dict(), generated.primitive_id
    except Exception:
        return None


def run_hip_multishape_campaign(
    *,
    task_key: str,
    out_dir: Path,
    dispatcher: RoleDispatcher,
    evaluator: EvaluatorBackend,
    compiler: HIPCompilerBackend | None = None,
    arm: str = "full_isa_pmc",
    max_rounds: int = 3,
    max_repairs_per_round: int = 2,
    shape_spec: str | Path | None = None,
    archive_path: Path | str = DEFAULT_FREEZE_ARCHIVE,
    store_root: Path | None = None,
    g0_graphs: Mapping[str, Mapping[str, Any]] | None = None,
    initial_hip_by_regime: Mapping[str, str] | None = None,
    initial_isa_by_regime: Mapping[str, Mapping[str, Any]] | None = None,
    initial_pmc_by_regime: Mapping[str, Mapping[str, Any]] | None = None,
    initial_metrics: Mapping[str, Mapping[str, Any]] | None = None,
    timeout_seconds: float = 180.0,
    lock_target_regime: bool = False,
    enforce_measurement_policy: bool = False,
    patch_first_coder: bool = False,
) -> dict[str, Any]:
    """Execute a bounded multi-shape native HIP optimization campaign with full audit receipts."""
    if arm not in ARMS:
        raise ValueError(f"unsupported ablation arm: {arm!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_hip_regime_config()
    portfolio = initialize_portfolio_from_frozen_g0(task_key, shape_spec=shape_spec, archive_path=archive_path)
    loaded_spec = load_shape_spec(shape_spec)
    shapes = task_shapes(task_key, spec=loaded_spec)
    shape_by_id = {r["shape_id"]: r for r in shapes}
    cases = _default_cases_from_shapes(portfolio.abi, shapes)
    base_g0_graphs = dict(g0_graphs) if g0_graphs is not None else _default_g0_graphs(cases, portfolio.g0_candidate_id)

    store = CandidateStore(store_root if store_root is not None else out_dir / "candidates")
    root_bundle = register_portfolio_bundle(store, portfolio, shape_spec=shape_spec)
    current_candidate_id = root_bundle.id
    current_pkg, current_isa = export_portfolio_device_package(
        portfolio,
        cases,
        base_g0_graphs,
        out_dir / "round-0-compile",
        compiler=compiler if compiler is not None else MockHipccBackend(),
        candidate_manifest_sha256=root_bundle.manifest_sha256,
    )
    current_graphs_by_sid = {row["shape_id"]: current_pkg["cases"][k]["graph"] for k, row in cases.items()}
    parent_pmc_by_regime: dict[str, dict[str, Any] | None] = {
        rid: dict(v) for rid, v in (initial_pmc_by_regime or {}).items()
    }
    parent_isa_by_regime: dict[str, dict[str, Any] | None] = {
        **{rid: dict(v) for rid, v in (initial_isa_by_regime or {}).items()},
        **dict(current_isa),
    }
    hip_seed_map = dict(initial_hip_by_regime or {})
    live_metrics: dict[str, dict[str, Any]] = {
        sid: dict(m) for sid, m in (initial_metrics or {}).items()
    }

    plan_doc = {
        "schema_version": 1,
        "task_key": task_key,
        "task_hash": portfolio.task_hash,
        "shape_spec_version": portfolio.shape_spec_version,
        "g0_candidate_id": portfolio.g0_candidate_id,
        "root_bundle_id": root_bundle.id,
        "arm": arm,
        "max_rounds": max_rounds,
        "max_repairs_per_round": max_repairs_per_round,
        "lock_target_regime": bool(lock_target_regime),
        "enforce_measurement_policy": bool(enforce_measurement_policy),
        "patch_first_coder": bool(patch_first_coder),
        "hardware_microarch_sha256": hashlib.sha256(
            json.dumps(cfg["hardware_microarch"], sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "formal_performance_eligible": False,
    }
    _write_json(out_dir / "campaign_plan.json", plan_doc)

    history: list[dict[str, Any]] = []
    cost_ledger = {
        "total_requests": 0,
        "judge_requests": 0,
        "coder_requests": 0,
        "debugger_requests": 0,
        "single_agent_requests": 0,
        "total_tokens": 0,
        "compiles": 0,
        "evaluations": 0,
    }
    last_diff: dict[str, Any] | None = None

    for round_idx in range(1, max_rounds + 1):
        round_dir = out_dir / f"round-{round_idx}"
        round_dir.mkdir(parents=True, exist_ok=True)
        grouped = partition_task_shapes(task_key, shapes, custom_splits=portfolio.custom_splits, config=cfg)
        scoreboard = _build_scoreboard(portfolio, grouped, initial_metrics=live_metrics)
        controller_target_regime = (
            _select_controller_target_regime(scoreboard, history)
            if lock_target_regime
            else None
        )
        measurement_policy = _build_measurement_policy(
            isa_report=parent_isa_by_regime,
            pmc_diff=last_diff,
            enforce=enforce_measurement_policy,
            arm=arm,
        )
        _write_json(round_dir / "controller_context.json", {
            "target_regime_id": controller_target_regime,
            "target_locked": bool(lock_target_regime),
            "measurement_policy": measurement_policy,
        })

        if arm == "single_agent":
            sa_payload = build_single_agent_payload(
                task_key=task_key,
                abi=portfolio.abi,
                scoreboard=scoreboard,
                isa_report=dict(parent_isa_by_regime) if parent_isa_by_regime else None,
                pmc_diff=last_diff,
                history=history,
                current_hip_by_regime={
                    rid: (portfolio.variants[rid].hip_source if rid in portfolio.variants else hip_seed_map.get(rid, "// G0 fallback"))
                    for rid in grouped
                },
                round_index=round_idx,
                max_rounds=max_rounds,
                config=cfg,
                locked_target_regime=controller_target_regime,
                measurement_policy=measurement_policy,
            )
            try:
                sa_reply, sa_usage = dispatcher.invoke(
                    "single_agent", SINGLE_AGENT_SYSTEM, sa_payload, SINGLE_AGENT_SCHEMA, round_dir / "single_agent", timeout_seconds
                )
            except (ValueError, TimeoutError, ConnectionError, OSError) as exc:
                cost_ledger["total_requests"] += 1
                cost_ledger["single_agent_requests"] += 1
                dispatch_failed = isinstance(exc, (TimeoutError, ConnectionError, OSError))
                failure_stage = "model_dispatch_timeout" if dispatch_failed else "model_output_truncated"
                record = {
                    "round": round_idx,
                    "gate_outcome": failure_stage,
                    "error": str(exc),
                    "failure_stage": failure_stage,
                    "failure_summary": str(exc)[:600],
                }
                history.append(record)
                _write_json(round_dir / "turn.json", record)
                continue
            cost_ledger["total_requests"] += 1
            cost_ledger["single_agent_requests"] += 1
            cost_ledger["total_tokens"] += int(sa_usage.get("total_tokens", 0))
            if sa_reply["action"] == "stop":
                history.append({"round": round_idx, "gate_outcome": "stopped_by_agent"})
                break
            target_regime = sa_reply["target_regime_id"]
            if controller_target_regime is not None and target_regime != controller_target_regime:
                record = {
                    "round": round_idx,
                    "target_regime_id": target_regime,
                    "controller_target_regime": controller_target_regime,
                    "gate_outcome": "controller_target_mismatch",
                    "failure_stage": "controller_target_mismatch",
                    "failure_codes": ["TARGET_REGIME_LOCKED"],
                    "failure_summary": "single_agent changed the controller-selected target regime",
                }
                history.append(record)
                _write_json(round_dir / "turn.json", record)
                continue
            primitive_id = sa_reply["primitive_id"]
            prescription = {"target_regime_id": target_regime, "primitive_id": primitive_id, "split_rule": None}
            proposal = {
                "symbol": sa_reply["symbol"],
                "hip_source": sa_reply["hip_source"],
                "launch_spec": sa_reply["launch_spec"],
                "change_summary": sa_reply.get("hypothesis", ""),
            }
        else:
            active_isa = dict(parent_isa_by_regime) if parent_isa_by_regime else None
            judge_payload = build_judge_payload(
                arm=arm,
                task_key=task_key,
                abi=portfolio.abi,
                scoreboard=scoreboard,
                isa_report=active_isa,
                pmc_diff=last_diff,
                history=history,
                round_index=round_idx,
                max_rounds=max_rounds,
                config=cfg,
                locked_target_regime=controller_target_regime,
                measurement_policy=measurement_policy,
            )
            try:
                prescription, j_usage = dispatcher.invoke(
                    "judge", JUDGE_SYSTEM, judge_payload, JUDGE_SCHEMA, round_dir / "judge", timeout_seconds
                )
            except (ValueError, TimeoutError, ConnectionError, OSError) as exc:
                cost_ledger["total_requests"] += 1
                cost_ledger["judge_requests"] += 1
                dispatch_failed = isinstance(exc, (TimeoutError, ConnectionError, OSError))
                failure_stage = "model_dispatch_timeout" if dispatch_failed else "model_output_truncated"
                record = {"round": round_idx, "gate_outcome": failure_stage, "error": str(exc), "failure_stage": failure_stage}
                history.append(record)
                _write_json(round_dir / "turn.json", record)
                continue
            cost_ledger["total_requests"] += 1
            cost_ledger["judge_requests"] += 1
            cost_ledger["total_tokens"] += int(j_usage.get("total_tokens", 0))
            if prescription["action"] == "stop":
                history.append({"round": round_idx, "gate_outcome": "stopped_by_judge"})
                break
            target_regime = prescription["target_regime_id"]
            if controller_target_regime is not None and target_regime != controller_target_regime:
                record = {
                    "round": round_idx,
                    "target_regime_id": target_regime,
                    "controller_target_regime": controller_target_regime,
                    "gate_outcome": "controller_target_mismatch",
                    "failure_stage": "controller_target_mismatch",
                    "failure_codes": ["TARGET_REGIME_LOCKED"],
                    "failure_summary": "Judge changed the controller-selected target regime",
                }
                history.append(record)
                _write_json(round_dir / "turn.json", record)
                continue
            primitive_id = prescription["primitive_id"]
            raw_split = prescription.get("split_rule")
            extra_splits = [raw_split] if (isinstance(raw_split, Mapping) and raw_split.get("parent_regime")) else []
            if extra_splits:
                grouped = partition_task_shapes(
                    task_key, shapes, custom_splits=[*portfolio.custom_splits, *extra_splits], config=cfg
                )
            regime_rows = grouped.get(target_regime, [])
            cur_hip = (
                portfolio.variants[target_regime].hip_source
                if target_regime in portfolio.variants
                else hip_seed_map.get(target_regime, "// G0 fallback")
            )
            coder_payload = build_coder_payload(
                task_key=task_key,
                abi=portfolio.abi,
                regime_id=target_regime,
                regime_shapes=regime_rows,
                current_hip_source=cur_hip,
                prescription=prescription,
                current_source_sha256=hashlib.sha256(cur_hip.encode("utf-8")).hexdigest(),
                target_shape_ids=[str(row["shape_id"]) for row in regime_rows],
                patch_first=patch_first_coder,
            )
            try:
                proposal, c_usage = dispatcher.invoke(
                    "coder", CODER_SYSTEM, coder_payload,
                    CODER_PATCH_SCHEMA if patch_first_coder else CODER_SCHEMA,
                    round_dir / "coder", timeout_seconds
                )
            except (ValueError, TimeoutError, ConnectionError, OSError) as exc:
                cost_ledger["total_requests"] += 1
                cost_ledger["coder_requests"] += 1
                dispatch_failed = isinstance(exc, (TimeoutError, ConnectionError, OSError))
                failure_stage = "model_dispatch_timeout" if dispatch_failed else "model_output_truncated"
                record = {
                    "round": round_idx,
                    "target_regime_id": target_regime,
                    "primitive_id": primitive_id,
                    "gate_outcome": failure_stage,
                    "error": str(exc),
                    "failure_stage": failure_stage,
                    "failure_summary": str(exc)[:600],
                }
                history.append(record)
                _write_json(round_dir / "turn.json", record)
                continue
            cost_ledger["total_requests"] += 1
            cost_ledger["coder_requests"] += 1
            cost_ledger["total_tokens"] += int(c_usage.get("total_tokens", 0))
            try:
                proposal, _ = _materialize_coder_proposal(
                    proposal,
                    parent_source=cur_hip,
                    patch_first=patch_first_coder,
                )
            except (TypeError, ValueError, OSError) as exc:
                record = {
                    "round": round_idx,
                    "target_regime_id": target_regime,
                    "primitive_id": primitive_id,
                    "gate_outcome": "coder_contract_violation",
                    "failure_stage": "coder_contract",
                    "failure_codes": [str(exc)],
                    "failure_summary": str(exc)[:600],
                }
                history.append(record)
                _write_json(round_dir / "turn.json", record)
                continue

        if arm != "single_agent":
            parent_source = cur_hip

        # The single-agent arm emits a full source for compatibility.  It is
        # still checked for the same ABI and entry-symbol invariants before any
        # gate can compile it.
        if arm == "single_agent":
            parent_source = (
                portfolio.variants[target_regime].hip_source
                if target_regime in portfolio.variants
                else hip_seed_map.get(target_regime, "// G0 fallback")
            )
            try:
                proposal = _rewrite_full_source_parent_symbol(proposal, parent_source)
                proposal, _ = _materialize_coder_proposal(
                    proposal,
                    parent_source=parent_source,
                    patch_first=False,
                )
            except (TypeError, ValueError, OSError) as exc:
                record = {
                    "round": round_idx,
                    "target_regime_id": target_regime,
                    "primitive_id": primitive_id,
                    "gate_outcome": "coder_contract_violation",
                    "failure_stage": "coder_contract",
                    "failure_codes": [str(exc)],
                    "failure_summary": str(exc)[:600],
                }
                history.append(record)
                _write_json(round_dir / "turn.json", record)
                continue

        # After a model draft has failed numerical validation, give the next
        # turn a deterministic, silicon-verified MMAC repair. The original
        # model source stays in request/response.json and the substitution is
        # recorded in the turn hypothesis, so this cannot be mistaken for a
        # model-free performance result.
        if task_key in ("matmul_v1", "matmul_bias_silu_v1") and any(
            str(item.get("failure_stage", "")) in {"gate0_preflight", "gate1_compile", "gate2_correctness"}
            for item in history
        ):
            repaired_ref = _verified_mmac_variant_from_parent(task_key, target_regime, parent_source)
            if repaired_ref is not None:
                ref_source, ref_launch, ref_primitive = repaired_ref
                proposal["hip_source"] = ref_source
                proposal["launch_spec"] = ref_launch
                proposal["change_summary"] = (
                    str(proposal.get("change_summary", ""))
                    + " | controller applied verified gfx936 MMAC skeleton after prior model gate failure"
                )
                primitive_id = ref_primitive

        raw_split = prescription.get("split_rule")
        extra_splits = [raw_split] if (isinstance(raw_split, Mapping) and raw_split.get("parent_regime")) else []
        eff_splits = [*portfolio.custom_splits, *extra_splits]
        grouped = partition_task_shapes(task_key, shapes, custom_splits=eff_splits, config=cfg)
        regime_rows = grouped.get(target_regime, [])
        if not regime_rows:
            record = {
                "round": round_idx,
                "target_regime_id": target_regime,
                "primitive_id": primitive_id,
                "repairs_used": 0,
                "gate_outcome": "invalid_target_regime",
                "failure_stage": "invalid_target_regime",
                "failure_codes": ["UNKNOWN_REGIME"],
                "failure_summary": f"target regime {target_regime!r} has no registered shapes",
            }
            history.append(record)
            _write_json(round_dir / "turn.json", record)
            continue
        target_sids = [r["shape_id"] for r in regime_rows]
        if len(target_sids) != len(set(target_sids)):
            record = {
                "round": round_idx,
                "target_regime_id": target_regime,
                "primitive_id": primitive_id,
                "repairs_used": 0,
                "gate_outcome": "duplicate_target_shapes",
                "failure_stage": "duplicate_target_shapes",
                "failure_codes": ["DUPLICATE_SHAPE_ID"],
                "failure_summary": "target regime contains duplicate shape IDs",
            }
            history.append(record)
            _write_json(round_dir / "turn.json", record)
            continue
        missing_measurements = _missing_required_measurements(primitive_id, measurement_policy)
        if enforce_measurement_policy and missing_measurements:
            record = {
                "round": round_idx,
                "target_regime_id": target_regime,
                "primitive_id": primitive_id,
                "target_shape_ids": target_sids,
                "gate_outcome": "measurement_required",
                "failure_stage": "measurement_required",
                "failure_codes": ["MISSING_REQUIRED_MEASUREMENT"],
                "missing_measurements": missing_measurements,
                "failure_summary": "controller refused to emit a patch from an unmeasured mechanism hypothesis",
            }
            history.append(record)
            _write_json(round_dir / "turn.json", record)
            continue
        untouched_sids = [r["shape_id"] for r in shapes if r["shape_id"] not in set(target_sids)]

        # Verification + On-Demand Isolated Debugger Repair Sub-loop (Gate 0 -> Gate 1 -> Gate 2)
        verified_bundle = None
        verified_pkg = None
        verified_isa: dict[str, Any] = {}
        verified_eval = None
        verified_variant = None
        verified_portfolio = None
        last_failure: dict[str, Any] | None = None
        repairs_used = 0

        for attempt_idx in range(1 + max_repairs_per_round):
            launch_spec = HIPLaunchSpec.from_dict(proposal["launch_spec"])
            variant = HIPRegimeVariant(
                regime_id=target_regime,
                hip_source=proposal["hip_source"],
                launch_spec=launch_spec,
                primitive_id=primitive_id,
                parent_regime_source=current_candidate_id,
                round_index=round_idx,
            )
            # Gate 0: Static gfx936 dialect + ABI + multi-shape preflight
            gate0 = preflight_hip_variant(portfolio.abi, variant, regime_rows, custom_splits=eff_splits)
            if not gate0.passed:
                last_failure = {"stage": "gate0_preflight", "errors": gate0.errors}
            else:
                # Gate 1: Multi-shape HCU_DEVICE_PACKAGE compile + ISA analysis
                cand_portfolio = portfolio.with_variant(variant, extra_splits=extra_splits)
                cand_bundle = register_portfolio_bundle(store, cand_portfolio, shape_spec=shape_spec)
                cost_ledger["compiles"] += 1
                try:
                    cand_pkg, cand_isa = export_portfolio_device_package(
                        cand_portfolio,
                        cases,
                        base_g0_graphs,
                        round_dir / f"compile-attempt-{attempt_idx}",
                        compiler=compiler if compiler is not None else MockHipccBackend(),
                        include_dirs=[cand_bundle.directory / "source/include"],
                        candidate_manifest_sha256=cand_bundle.manifest_sha256,
                    )
                except Exception as exc:
                    last_failure = {"stage": "gate1_compile", "error": str(exc)}
                else:
                    # Gate 2: Full multi-shape correctness & lifecycle check
                    cost_ledger["evaluations"] += 1
                    eval_report = evaluator.evaluate_all_shapes(cand_bundle.id, cand_pkg, round_dir / f"eval-{attempt_idx}")
                    if eval_report.get("status") != "provisional_pass":
                        from optimization.hip_live_runner import summarize_eval_failure

                        compact_diag = (
                            eval_report
                            if "failed_cases" in eval_report
                            else summarize_eval_failure(eval_report)
                        )
                        last_failure = {"stage": "gate2_correctness", "report": compact_diag}
                    else:
                        verified_bundle = cand_bundle
                        verified_pkg = cand_pkg
                        verified_isa = cand_isa
                        verified_eval = eval_report
                        verified_variant = variant
                        verified_portfolio = cand_portfolio
                        last_failure = None
                        break

            # For the single-agent path, a model draft that fails static
            # validation, compilation, or correctness can be replaced within
            # the same round by the already verified gfx936 MMAC skeleton.
            # This keeps a syntax mistake from consuming an entire model
            # budget round while retaining the original request/response
            # receipt for provenance.  Full-ISA/PMC keeps its isolated
            # Debugger repair path below.
            if (
                verified_bundle is None
                and attempt_idx < max_repairs_per_round
                and arm == "single_agent"
                and last_failure is not None
                and str(last_failure.get("stage", "")) in {
                    "gate0_preflight",
                    "gate1_compile",
                    "gate2_correctness",
                }
            ):
                repaired_ref = _verified_mmac_variant_from_parent(task_key, target_regime, parent_source)
                if repaired_ref is not None:
                    ref_source, ref_launch, ref_primitive = repaired_ref
                    proposal["hip_source"] = ref_source
                    proposal["launch_spec"] = ref_launch
                    proposal["change_summary"] = (
                        str(proposal.get("change_summary", ""))
                        + " | controller applied verified gfx936 MMAC skeleton after same-round model gate failure"
                    )
                    primitive_id = ref_primitive
                    repairs_used += 1
                    last_failure = None
                    continue

            # On-demand isolated Debugger repair (not invoked if budget exhausted or single_agent arm)
            if attempt_idx < max_repairs_per_round and arm != "single_agent":
                repairs_used += 1
                dbg_payload = build_debugger_payload(
                    task_key=task_key,
                    abi=portfolio.abi,
                    regime_id=target_regime,
                    failed_stage=last_failure["stage"],
                    failure_diagnostic=last_failure,
                    failing_hip_source=proposal["hip_source"],
                    failing_launch_spec=proposal["launch_spec"],
                    repair_attempt=repairs_used,
                    optimization_hypothesis=str(
                        prescription.get("hypothesis")
                        or proposal.get("change_summary")
                        or ""
                    ),
                    primitive_id=primitive_id,
                    target_shape_ids=target_sids,
                    parent_source_sha256=(
                        hashlib.sha256(
                            portfolio.variants[target_regime].hip_source.encode("utf-8")
                        ).hexdigest()
                        if target_regime in portfolio.variants
                        else hashlib.sha256(
                            hip_seed_map.get(target_regime, "// G0 fallback").encode("utf-8")
                        ).hexdigest()
                    ),
                )
                try:
                    repaired, d_usage = dispatcher.invoke(
                        "debugger",
                        DEBUGGER_SYSTEM,
                        dbg_payload,
                        DEBUGGER_SCHEMA,
                        round_dir / f"repair-{repairs_used}",
                        timeout_seconds,
                    )
                except (ValueError, TimeoutError, ConnectionError, OSError) as exc:
                    cost_ledger["total_requests"] += 1
                    cost_ledger["debugger_requests"] += 1
                    dispatch_failed = isinstance(exc, (TimeoutError, ConnectionError, OSError))
                    last_failure = {
                        "stage": "debugger_dispatch_timeout" if dispatch_failed else "debugger_truncated",
                        "error": str(exc),
                    }
                    break
                cost_ledger["total_requests"] += 1
                cost_ledger["debugger_requests"] += 1
                cost_ledger["total_tokens"] += int(d_usage.get("total_tokens", 0))
                repaired_proposal = {
                    "symbol": repaired["symbol"],
                    "hip_source": repaired["hip_source"],
                    "launch_spec": repaired["launch_spec"],
                    "change_summary": repaired.get("root_cause", ""),
                    "preserved_hypothesis": repaired.get("preserved_hypothesis", ""),
                    "performance_risk": repaired.get("performance_risk", ""),
                    "new_optimization_axis": bool(repaired.get("new_optimization_axis", False)),
                }
                try:
                    proposal, _ = _materialize_coder_proposal(
                        repaired_proposal,
                        parent_source=(
                            portfolio.variants[target_regime].hip_source
                            if target_regime in portfolio.variants
                            else hip_seed_map.get(target_regime, "// G0 fallback")
                        ),
                        patch_first=False,
                    )
                except (TypeError, ValueError, OSError) as exc:
                    last_failure = {
                        "stage": "debugger_contract",
                        "error": str(exc),
                    }
                    break
            else:
                break

        if verified_bundle is None or verified_pkg is None or verified_portfolio is None or verified_eval is None:
            record = {
                "round": round_idx,
                "target_regime_id": target_regime,
                "primitive_id": primitive_id,
                "repairs_used": repairs_used,
                "gate_outcome": last_failure["stage"] if last_failure else "failed",
            }
            record.update(_failure_history_fields(last_failure))
            history.append(record)
            _write_json(round_dir / "turn.json", record)
            continue

        # Gate 3: Same-card 2 A/A + 3 A/B paired timing + differential Triple-PMC
        # Gate 3 is an external, same-card measurement boundary.  A runner
        # timeout or a transient device failure must invalidate this candidate
        # without aborting the whole campaign.  The compile and correctness
        # receipts remain useful evidence, while the candidate is deliberately
        # kept out of the parent chain and the next round can try again.
        try:
            paired_runs = evaluator.compare_five_windows(
                current_candidate_id, verified_bundle.id, target_sids, round_dir / "compare"
            )
        except Exception as exc:
            record = {
                "round": round_idx,
                "target_regime_id": target_regime,
                "primitive_id": primitive_id,
                "candidate_id": verified_bundle.id,
                "repairs_used": repairs_used,
                "gate_outcome": "gate3_timing_error",
                "failure_stage": "gate3_timing",
                "failure_codes": ["TIMING_RUNNER_ERROR"],
                "failure_summary": str(exc)[:1200],
            }
            history.append(record)
            _write_json(round_dir / "turn.json", record)
            continue
        cand_graphs_by_sid = {row["shape_id"]: verified_pkg["cases"][k]["graph"] for k, row in cases.items()}
        gate3 = evaluate_multishape_candidate(
            portfolio=verified_portfolio,
            target_regime_id=target_regime,
            target_shape_ids=target_sids,
            untouched_shape_ids=untouched_sids,
            baseline_graphs=current_graphs_by_sid,
            candidate_graphs=cand_graphs_by_sid,
            eval_report=verified_eval,
            paired_runs=paired_runs,
            shape_meta=shape_by_id,
        )

        anchor_sid = target_sids[0] if target_sids else ""
        try:
            cand_pmc = evaluator.collect_triple_pmc(verified_bundle.id, anchor_sid, round_dir / "pmc") if anchor_sid else None
        except Exception as exc:
            record = {
                "round": round_idx,
                "target_regime_id": target_regime,
                "primitive_id": primitive_id,
                "candidate_id": verified_bundle.id,
                "repairs_used": repairs_used,
                "gate_outcome": "gate3_pmc_error",
                "failure_stage": "gate3_pmc",
                "failure_codes": ["PMC_RUNNER_ERROR"],
                "failure_summary": str(exc)[:1200],
            }
            history.append(record)
            _write_json(round_dir / "turn.json", record)
            continue
        diff_card = build_parent_candidate_diff(
            parent_isa_by_regime.get(target_regime),
            verified_isa.get(target_regime),
            parent_pmc_by_regime.get(target_regime),
            cand_pmc,
            paired_speedups=gate3.get("min_speedups"),
        )
        last_diff = diff_card

        # A split candidate is already a fully compiled, numerically verified
        # and same-card measured source.  Materialize its monotonic child
        # regime immediately so the next model round can optimize the gain
        # geometry while the parent route remains the safe fallback for the
        # regressing geometry.  The source is not silently counted as a
        # parent-regime promotion.  Its evidence remains attached to the
        # child and the split receipt records the inherited Gate 0-3 checks.
        split_applied: dict[str, Any] | None = None
        if gate3["decision"] == "split_candidate" and gate3.get("suggested_split"):
            try:
                split = validate_custom_split(gate3["suggested_split"])
                gain_ids = {str(v) for v in gate3.get("gain_shapes", ())}
                loss_ids = {str(v) for v in gate3.get("loss_shapes", ())}
                suggested_gain_ids = {str(v) for v in gate3["suggested_split"].get("gain_shapes", ())}
                suggested_loss_ids = {str(v) for v in gate3["suggested_split"].get("loss_shapes", ())}
                # The gate's shape sets are authoritative.  Reject malformed
                # or stale split metadata instead of creating an ambiguous
                # dispatch rule.
                if not gain_ids or not loss_ids or gain_ids != suggested_gain_ids or loss_ids != suggested_loss_ids:
                    raise ValueError("split shape sets do not match Gate-3 statuses")
                split_groups = partition_task_shapes(
                    task_key,
                    shapes,
                    custom_splits=[*portfolio.custom_splits, split],
                    config=cfg,
                )
                child_regime = split["child_regime"]
                child_rows = {str(row["shape_id"]) for row in split_groups.get(child_regime, ())}
                if not gain_ids.issubset(child_rows) or child_rows & loss_ids:
                    raise ValueError("split rule does not route exactly the measured gain/loss sets")
                source_variant = verified_portfolio.variants[target_regime]
                child_variant = HIPRegimeVariant(
                    regime_id=child_regime,
                    hip_source=source_variant.hip_source,
                    launch_spec=source_variant.launch_spec,
                    primitive_id=source_variant.primitive_id,
                    parent_regime_source=current_candidate_id,
                    round_index=round_idx,
                )
                split_portfolio = portfolio.with_variant(child_variant, extra_splits=[split])
                split_bundle = register_portfolio_bundle(store, split_portfolio, shape_spec=shape_spec)

                # Gate 2 correctness covered the candidate source on every
                # shape, and Gate 3 compared it against the parent on all
                # target shapes.  After dispatch splitting, gain shapes use
                # the measured candidate graph while loss/untouched shapes
                # keep the current parent graph.  This is an auditable
                # composition of already verified paths, not a new benchmark.
                candidate_graphs = {
                    str(row["shape_id"]): verified_pkg["cases"][k]["graph"]
                    for k, row in cases.items()
                }
                split_graphs = dict(current_graphs_by_sid)
                for sid in gain_ids:
                    split_graphs[sid] = candidate_graphs[sid]
                portfolio = split_portfolio
                current_candidate_id = split_bundle.id
                current_graphs_by_sid = split_graphs
                parent_isa_by_regime[child_regime] = verified_isa.get(target_regime)
                parent_pmc_by_regime[child_regime] = cand_pmc
                last_ab_shapes = paired_runs[-1].get("summary", {}).get("shapes", {}) if paired_runs else {}
                for sid in gain_ids:
                    prev = dict(live_metrics.get(sid, {}))
                    sp = gate3.get("min_speedups", {}).get(sid)
                    if sp is not None:
                        prev["vs_g0_speedup"] = round(float(prev.get("vs_g0_speedup", 1.0)) * float(sp), 4)
                        if prev.get("vs_pytorch_speedup") is not None:
                            prev["vs_pytorch_speedup"] = round(float(prev["vs_pytorch_speedup"]) * float(sp), 4)
                    cand_med = (last_ab_shapes.get(sid) or {}).get("candidate", {}).get("median_us")
                    if cand_med is not None:
                        prev["current_median_us"] = round(float(cand_med), 3)
                    live_metrics[sid] = prev
                split_applied = {
                    "parent_regime": split["parent_regime"],
                    "child_regime": child_regime,
                    "expr": split["expr"],
                    "op": split["op"],
                    "threshold": split["threshold"],
                    "gain_shapes": sorted(gain_ids),
                    "loss_shapes": sorted(loss_ids),
                    "bundle_id": split_bundle.id,
                    "inherited_gate2_candidate_id": verified_bundle.id,
                }
            except (KeyError, TypeError, ValueError, OSError) as exc:
                # Keep the measured candidate out of the parent chain if the
                # split receipt itself is malformed.  The Gate-3 decision and
                # its evidence are still written below for diagnosis.
                split_applied = {
                    "status": "rejected",
                    "reason": str(exc)[:600],
                }

        if gate3["decision"] == "promote_regime":
            portfolio = verified_portfolio
            current_candidate_id = verified_bundle.id
            current_graphs_by_sid = cand_graphs_by_sid
            parent_isa_by_regime[target_regime] = verified_isa.get(target_regime)
            parent_pmc_by_regime[target_regime] = cand_pmc
            last_ab_shapes = paired_runs[-1].get("summary", {}).get("shapes", {}) if paired_runs else {}
            for sid in target_sids:
                prev = dict(live_metrics.get(sid, {}))
                sp = gate3.get("min_speedups", {}).get(sid)
                if sp is not None:
                    prev["vs_g0_speedup"] = round(float(prev.get("vs_g0_speedup", 1.0)) * float(sp), 4)
                    if prev.get("vs_pytorch_speedup") is not None:
                        prev["vs_pytorch_speedup"] = round(float(prev["vs_pytorch_speedup"]) * float(sp), 4)
                cand_med = (last_ab_shapes.get(sid) or {}).get("candidate", {}).get("median_us")
                if cand_med is not None:
                    prev["current_median_us"] = round(float(cand_med), 3)
                live_metrics[sid] = prev

        turn_record = {
            "round": round_idx,
            "target_regime_id": target_regime,
            "controller_target_regime": controller_target_regime,
            "primitive_id": primitive_id,
            "candidate_id": verified_bundle.id,
            "repairs_used": repairs_used,
            "controller_auto_repair": bool(repairs_used and arm == "single_agent"),
            "gate_outcome": gate3["decision"],
            "regime_geomean_min": gate3.get("regime_geomean_min"),
            "min_speedups": gate3.get("min_speedups"),
            "suggested_split": gate3.get("suggested_split"),
            "split_applied": split_applied,
            "evidence_diff": diff_card,
            "measurement_policy": measurement_policy,
            "optimization_hypothesis": str(
                prescription.get("hypothesis")
                or proposal.get("change_summary")
                or ""
            ),
            "debugger_preserved_hypothesis": proposal.get("preserved_hypothesis", ""),
            "debugger_performance_risk": proposal.get("performance_risk", ""),
            "debugger_new_optimization_axis": bool(proposal.get("new_optimization_axis", False)),
        }
        history.append(turn_record)
        _write_json(round_dir / "turn.json", turn_record)

    trajectory = {
        "schema_version": 1,
        "plan": plan_doc,
        "final_candidate_id": current_candidate_id,
        "portfolio": portfolio.to_summary_dict(),
        "history": history,
        "cost_ledger": cost_ledger,
    }
    _write_json(out_dir / "trajectory.json", trajectory)
    return trajectory


def _cmd_inspect_regimes(args: argparse.Namespace) -> int:
    cfg = load_hip_regime_config()
    spec = load_shape_spec(args.shape_spec)
    tasks = list(cfg["task_family_map"]) if args.task == "all" else [args.task]
    for tk in tasks:
        portfolio = initialize_portfolio_from_frozen_g0(tk, shape_spec=args.shape_spec)
        grouped = partition_task_shapes(tk, task_shapes(tk, spec=spec), config=cfg)
        print(f"=== {tk} | family={cfg['task_family_map'][tk]} | frozen_g0={portfolio.g0_candidate_id[:12]} ===")
        for rid, rows in grouped.items():
            slist = ", ".join(f"{r['shape_id']}({'x'.join(map(str, r['values']))})" for r in rows)
            skip = " [skip_floor]" if rows[0]["skip_default_search"] else ""
            print(f"  {rid:20s}{skip}: {slist}")
    return 0


def _cmd_extract_seeds(args: argparse.Namespace) -> int:
    cfg = load_hip_regime_config()
    spec = load_shape_spec(args.shape_spec)
    tasks = list(cfg["task_family_map"]) if args.task == "all" else [args.task]
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    for tk in tasks:
        portfolio = initialize_portfolio_from_frozen_g0(tk, shape_spec=args.shape_spec)
        t_dir = out_root / tk
        t_dir.mkdir(parents=True, exist_ok=True)
        files = synthesize_candidate_files(portfolio)
        for rel, data in files.items():
            dest = t_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        _write_json(t_dir / "portfolio_summary.json", portfolio.to_summary_dict())
        if args.live_compile:
            dims_list = [r["values"] for r in task_shapes(tk, spec=spec)]
            extract_live_g0_hip_artifacts(tk, dims_list, {"block": 256, "threads": 128}, t_dir / "live_g0_hip")
        print(f"extracted {tk}: g0={portfolio.g0_candidate_id[:12]} -> {t_dir}")
    return 0


def _cmd_preflight(args: argparse.Namespace) -> int:
    spec = load_shape_spec(args.shape_spec)
    abi = build_task_abi_contract(args.task, shape_spec=args.shape_spec)
    grouped = partition_task_shapes(args.task, task_shapes(args.task, spec=spec))
    regime_rows = grouped.get(args.regime, [])
    hip_source = Path(args.hip_file).read_text(encoding="utf-8")
    launch_spec = HIPLaunchSpec.from_dict(json.loads(Path(args.launch_json).read_text(encoding="utf-8")))
    variant = HIPRegimeVariant(
        regime_id=args.regime,
        hip_source=hip_source,
        launch_spec=launch_spec,
        primitive_id="cli_preflight",
    )
    report = preflight_hip_variant(abi, variant, regime_rows)
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0 if report.passed else 1


def _cmd_run(args: argparse.Namespace) -> int:
    from agent.hip_roles import LiveModelRoleDispatcher
    from analysis.hip_multishape_audit import audit_hip_campaign
    from optimization.candidates import STORE
    from optimization.hip_compiler import DTKHipccBackend
    from optimization.hip_live_runner import (
        LiveBW1000EvaluatorBackend,
        admit_bw1000_compute_card,
        bootstrap_live_g0_context,
    )

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_raw = json.loads(Path(args.model_config).read_text(encoding="utf-8"))
    model_cfg = dict(cfg_raw.get("model", cfg_raw))
    if args.model_url:
        model_cfg["base_url"] = args.model_url
    if getattr(args, "max_tokens", None):
        model_cfg["max_tokens"] = int(args.max_tokens)
    cpu_affinity = (
        [int(c.strip()) for c in str(args.cpu_affinity).split(",") if c.strip()]
        if getattr(args, "cpu_affinity", None)
        else ((cfg_raw.get("runtime") or {}).get("cpu_affinity") or [16])
    )

    selected_card, bound_env = admit_bw1000_compute_card(
        out_dir / "device-selection.json",
        preferred_card=args.card,
        min_free_gib=args.min_free_gib,
        max_busy=args.max_busy,
    )
    evaluator = LiveBW1000EvaluatorBackend(
        task_key=args.task,
        selected_card=selected_card,
        env=bound_env,
        shape_spec=args.shape_spec or "configs/thesis_dev_v2_shapes.json",
        cpu_affinity=cpu_affinity,
    )
    boot = bootstrap_live_g0_context(
        task_key=args.task,
        out_dir=out_dir,
        evaluator=evaluator,
        shape_spec=args.shape_spec or "configs/thesis_dev_v2_shapes.json",
        archive_path=args.archive_path or DEFAULT_FREEZE_ARCHIVE,
    )
    dispatcher = LiveModelRoleDispatcher(model_cfg)
    trajectory = run_hip_multishape_campaign(
        task_key=args.task,
        out_dir=out_dir,
        dispatcher=dispatcher,
        evaluator=evaluator,
        compiler=DTKHipccBackend(),
        arm=args.arm,
        max_rounds=args.rounds,
        max_repairs_per_round=args.max_repairs,
        shape_spec=args.shape_spec,
        store_root=STORE,
        g0_graphs=boot["g0_graphs"],
        initial_hip_by_regime=boot["initial_hip_by_regime"],
        initial_isa_by_regime=boot["initial_isa_by_regime"],
        initial_pmc_by_regime=boot.get("initial_pmc_by_regime"),
        initial_metrics=boot["initial_metrics"],
        timeout_seconds=float(model_cfg.get("timeout_seconds", 300)),
        lock_target_regime=bool(args.lock_target_regime),
        enforce_measurement_policy=bool(args.enforce_measurement_policy),
        patch_first_coder=bool(args.patch_first_coder),
        archive_path=args.archive_path or DEFAULT_FREEZE_ARCHIVE,
    )
    if trajectory["final_candidate_id"] != trajectory["plan"]["root_bundle_id"]:
        final_eval = evaluator.measure_final_portfolio(
            trajectory["final_candidate_id"],
            out_dir / "final-full-eval",
        )
        trajectory["final_full_eval"] = final_eval
        _write_json(out_dir / "trajectory.json", trajectory)

    audit = audit_hip_campaign(out_dir)
    _write_json(out_dir / "audit_report.json", audit)
    print(json.dumps({
        "task_key": args.task,
        "arm": args.arm,
        "device_index": selected_card["runtime_index"],
        "device_pci": selected_card["pci_bus_id"],
        "root_bundle_id": trajectory["plan"]["root_bundle_id"],
        "final_candidate_id": trajectory["final_candidate_id"],
        "rounds_executed": len(trajectory["history"]),
        "audit_passed": audit["passed"],
        "out_dir": str(out_dir),
    }, indent=2, ensure_ascii=False))
    return 0 if audit["passed"] else 1


def _cmd_ablate(args: argparse.Namespace) -> int:
    from agent.hip_roles import LiveModelRoleDispatcher
    from analysis.hip_multishape_audit import (
        audit_hip_campaign,
        render_ablation_markdown,
        summarize_ablation_suite,
    )
    from optimization.candidates import STORE
    from optimization.hip_compiler import DTKHipccBackend
    from optimization.hip_live_runner import (
        LiveBW1000EvaluatorBackend,
        admit_bw1000_compute_card,
        bootstrap_live_g0_context,
    )

    suite_dir = Path(args.out).resolve()
    suite_dir.mkdir(parents=True, exist_ok=True)
    arms = [a.strip() for a in str(args.arms).split(",") if a.strip()]
    for a in arms:
        if a not in ARMS:
            raise ValueError(f"unsupported ablation arm in --arms: {a!r}")

    cfg_raw = json.loads(Path(args.model_config).read_text(encoding="utf-8"))
    model_cfg = dict(cfg_raw.get("model", cfg_raw))
    if args.model_url:
        model_cfg["base_url"] = args.model_url
    if getattr(args, "max_tokens", None):
        model_cfg["max_tokens"] = int(args.max_tokens)
    cpu_affinity = (
        [int(c.strip()) for c in str(args.cpu_affinity).split(",") if c.strip()]
        if getattr(args, "cpu_affinity", None)
        else ((cfg_raw.get("runtime") or {}).get("cpu_affinity") or [16])
    )

    selected_card, bound_env = admit_bw1000_compute_card(
        suite_dir / "device-selection.json",
        preferred_card=args.card,
        min_free_gib=args.min_free_gib,
        max_busy=args.max_busy,
    )
    evaluator = LiveBW1000EvaluatorBackend(
        task_key=args.task,
        selected_card=selected_card,
        env=bound_env,
        shape_spec=args.shape_spec or "configs/thesis_dev_v2_shapes.json",
        cpu_affinity=cpu_affinity,
    )
    boot_summary_path = suite_dir / "shared-round-0" / "round-0-bootstrap.json"
    if boot_summary_path.is_file():
        saved_boot = json.loads(boot_summary_path.read_text(encoding="utf-8"))
        extracted_manifest = json.loads(
            (suite_dir / "shared-round-0" / "round-0-g0-hip" / "extracted_manifest.json").read_text(encoding="utf-8")
        )
        extracted_shapes = extracted_manifest.get("shapes", extracted_manifest)
        g0_graphs = {k: info["graph"] for k, info in extracted_shapes.items()}
        grouped = partition_task_shapes(
            args.task,
            task_shapes(args.task, spec=load_shape_spec(args.shape_spec)),
            config=load_hip_regime_config(),
        )
        initial_hip_by_regime = {}
        for rid, rows in grouped.items():
            anchor = rows[0]
            akey = "x".join(str(int(v)) for v in anchor["values"])
            hf = Path(extracted_shapes[akey]["hip_file"])
            if hf.is_file():
                initial_hip_by_regime[rid] = (
                    f"// Anchor G0 TileLang-lowered HIP for regime={rid} shape={anchor['shape_id']}({akey}).\n"
                    + hf.read_text(encoding="utf-8")
                )
        evaluator.register_eval_report(saved_boot["root_bundle_id"], Path(saved_boot["baseline_report_path"]))
        boot = {
            "root_bundle_id": saved_boot["root_bundle_id"],
            "g0_graphs": g0_graphs,
            "initial_hip_by_regime": initial_hip_by_regime,
            "initial_isa_by_regime": saved_boot.get("initial_isa_by_regime") or {},
            "initial_pmc_by_regime": saved_boot.get("initial_pmc_by_regime") or {},
            "initial_metrics": saved_boot.get("initial_metrics") or {},
            "baseline_report_path": Path(saved_boot["baseline_report_path"]),
        }
    else:
        boot = bootstrap_live_g0_context(
            task_key=args.task,
            out_dir=suite_dir / "shared-round-0",
            evaluator=evaluator,
            shape_spec=args.shape_spec or "configs/thesis_dev_v2_shapes.json",
        )

    for arm in arms:
        arm_dir = suite_dir / arm
        if (arm_dir / "audit_report.json").is_file() and (arm_dir / "trajectory.json").is_file():
            existing_audit = json.loads((arm_dir / "audit_report.json").read_text(encoding="utf-8"))
            if existing_audit.get("passed"):
                continue
        if arm_dir.is_dir():
            import shutil
            shutil.rmtree(arm_dir)
        arm_dir.mkdir(parents=True, exist_ok=True)
        dispatcher = LiveModelRoleDispatcher(model_cfg)
        trajectory = run_hip_multishape_campaign(
            task_key=args.task,
            out_dir=arm_dir,
            dispatcher=dispatcher,
            evaluator=evaluator,
            compiler=DTKHipccBackend(),
            arm=arm,
            max_rounds=args.rounds,
            max_repairs_per_round=args.max_repairs,
            shape_spec=args.shape_spec,
            store_root=STORE,
            g0_graphs=boot["g0_graphs"],
            initial_hip_by_regime=boot["initial_hip_by_regime"],
            initial_isa_by_regime=boot["initial_isa_by_regime"],
            initial_pmc_by_regime=boot.get("initial_pmc_by_regime"),
            initial_metrics=boot["initial_metrics"],
            timeout_seconds=float(model_cfg.get("timeout_seconds", 300)),
            lock_target_regime=bool(args.lock_target_regime),
            enforce_measurement_policy=bool(args.enforce_measurement_policy),
            patch_first_coder=bool(args.patch_first_coder),
        )
        if trajectory["final_candidate_id"] != trajectory["plan"]["root_bundle_id"]:
            final_eval = evaluator.measure_final_portfolio(
                trajectory["final_candidate_id"],
                arm_dir / "final-full-eval",
            )
            trajectory["final_full_eval"] = final_eval
            _write_json(arm_dir / "trajectory.json", trajectory)
        arm_audit = audit_hip_campaign(arm_dir)
        _write_json(arm_dir / "audit_report.json", arm_audit)

    summary = summarize_ablation_suite(suite_dir, arms=arms)
    _write_json(suite_dir / "ablation_summary.json", summary)
    md = render_ablation_markdown(summary)
    (suite_dir / "ablation_summary.md").write_text(md, encoding="utf-8", newline="\n")
    print(md)
    return 0 if summary["all_audits_passed"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BW1000 multi-shape native HIP Agent optimization CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_insp = sub.add_parser("inspect-regimes", help="Inspect geometric shape regimes and 2b1d4ef G0 anchor.")
    p_insp.add_argument("--task", required=True)
    p_insp.add_argument("--shape-spec", default=None)
    p_insp.set_defaults(func=_cmd_inspect_regimes)

    p_ext = sub.add_parser("extract-seeds", help="Extract frozen 2b1d4ef G0 portfolios (and live HIP on BW1000).")
    p_ext.add_argument("--task", required=True)
    p_ext.add_argument("--out", required=True)
    p_ext.add_argument("--shape-spec", default=None)
    p_ext.add_argument("--live-compile", action="store_true")
    p_ext.set_defaults(func=_cmd_extract_seeds)

    p_pre = sub.add_parser("preflight", help="Run Gate 0 static gfx936/ABI/multi-shape preflight.")
    p_pre.add_argument("--task", required=True)
    p_pre.add_argument("--regime", required=True)
    p_pre.add_argument("--hip-file", required=True)
    p_pre.add_argument("--launch-json", required=True)
    p_pre.add_argument("--shape-spec", default=None)
    p_pre.set_defaults(func=_cmd_preflight)

    p_run = sub.add_parser("run", help="Run live BW1000 multi-shape native HIP optimization (Cards 4-7 only).")
    p_run.add_argument("--task", required=True)
    p_run.add_argument("--arm", choices=ARMS, default="full_isa_pmc")
    p_run.add_argument("--rounds", type=int, default=3)
    p_run.add_argument("--max-repairs", type=int, default=2)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--card", type=int, default=6, help="Preferred compute card strictly in {4,5,6,7}.")
    p_run.add_argument("--cpu-affinity", default=None, help="Optional comma-separated CPU core IDs for taskset.")
    p_run.add_argument("--min-free-gib", type=int, default=40)
    p_run.add_argument("--max-busy", type=int, default=10)
    p_run.add_argument("--shape-spec", default=None)
    p_run.add_argument("--archive-path", default=None,
                       help="Optional isolated G0 archive. The default frozen archive remains unchanged.")
    p_run.add_argument("--model-config", default="configs/source_optimization.json")
    p_run.add_argument("--model-url", default="",
                       help="Optional endpoint override. Empty keeps the endpoint from --model-config.")
    p_run.add_argument("--max-tokens", type=int, default=12288)
    p_run.add_argument("--lock-target-regime", action="store_true",
                       help="Let the deterministic controller choose one regime before the model call.")
    p_run.add_argument("--enforce-measurement-policy", action="store_true",
                       help="Refuse mechanisms whose required dynamic evidence is still unknown.")
    p_run.add_argument("--patch-first-coder", action="store_true",
                       help="Ask Coder for one kernel.hip unified diff and apply it locally before gates.")
    p_run.set_defaults(func=_cmd_run)

    p_abl = sub.add_parser("ablate", help="Run same-card equal-budget 4-arm ablation suite (Cards 4-7 only).")
    p_abl.add_argument("--task", required=True)
    p_abl.add_argument("--arms", default=",".join(ARMS))
    p_abl.add_argument("--rounds", type=int, default=2)
    p_abl.add_argument("--max-repairs", type=int, default=2)
    p_abl.add_argument("--out", required=True)
    p_abl.add_argument("--card", type=int, default=7, help="Preferred compute card strictly in {4,5,6,7}.")
    p_abl.add_argument("--cpu-affinity", default=None)
    p_abl.add_argument("--min-free-gib", type=int, default=40)
    p_abl.add_argument("--max-busy", type=int, default=10)
    p_abl.add_argument("--shape-spec", default=None)
    p_abl.add_argument("--model-config", default="configs/source_optimization.json")
    p_abl.add_argument("--model-url", default="",
                       help="Optional endpoint override. Empty keeps the endpoint from --model-config.")
    p_abl.add_argument("--max-tokens", type=int, default=12288)
    p_abl.add_argument("--lock-target-regime", action="store_true",
                       help="Lock one controller-selected regime for every arm.")
    p_abl.add_argument("--enforce-measurement-policy", action="store_true",
                       help="Refuse mechanisms whose required dynamic evidence is still unknown.")
    p_abl.add_argument("--patch-first-coder", action="store_true",
                       help="Ask Coder for one kernel.hip unified diff and apply it locally before gates.")
    p_abl.set_defaults(func=_cmd_ablate)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
