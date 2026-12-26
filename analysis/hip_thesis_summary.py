"""Generate unified thesis Markdown report and 300-DPI matplotlib figures from archived JSON receipts.

STRICT SCIENTIFIC SEPARATION:
- Section 1 (Primary): Live `Qwen3.8-Flash-Next` multi-role Agent gains (`HIP-Forge v3/v4`),
  covering all completed operators, 4-arm ablations, and `N>=2` repeat statistics (mean +/- std, 95% CI).
- Section 2 (Reference Ceiling ONLY — NO LLM): Deterministic `gfx936` primitive-library sweep upper bound
  (Oracle / Ceiling), explicitly separated so it is NEVER mistaken for Agent-discovered gains.
- All runs are development evaluations (`formal_performance_eligible=false`) with `vs G0` and
  `vs PyTorch FP32 ref` denominators strictly separated.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

OP_ORDER = [
    ("add_relu_fp16_v1", "Add+ReLU"),
    ("silu_fp16_dev_v1", "SiLU"),
    ("swiglu_fp16_v1", "SwiGLU"),
    ("reduce_sum_v1", "ReduceSum"),
    ("softmax_v1", "Softmax"),
    ("rmsnorm_v1", "RMSNorm"),
    ("layernorm_compat_v1", "LayerNorm"),
    ("residual_rmsnorm_v1", "Res+RMSNorm"),
    ("matmul_v1", "MatMul"),
    ("matmul_bias_silu_v1", "MM+Bias+SiLU"),
]

# Oracle / deterministic primitive-library sweep upper bound (NO LLM invoked)
ORACLE_OP_PATHS: dict[str, str] = {
    "add_relu_fp16_v1": "results/hip_deep_opt_10op_20261223/add_relu_fp16_v1",
    "silu_fp16_dev_v1": "results/hip_deep_opt_10op_20261223/silu_fp16_dev_v1",
    "swiglu_fp16_v1": "results/hip_deep_opt_10op_20261223/swiglu_fp16_v1",
    "reduce_sum_v1": "results/hip_deep_opt_20261223/reduce_sum_v1_polish",
    "softmax_v1": "results/hip_deep_opt_10op_20261223/softmax_v1",
    "rmsnorm_v1": "results/hip_deep_opt_10op_20261223/rmsnorm_v1",
    "layernorm_compat_v1": "results/hip_deep_opt_20261223/layernorm_compat_v1",
    "residual_rmsnorm_v1": "results/hip_deep_opt_10op_20261223/residual_rmsnorm_v1",
    "matmul_v1": "results/hip_deep_opt_20261223/matmul_v1_v21",
    "matmul_bias_silu_v1": "results/hip_deep_opt_v22_20261224/matmul_bias_silu_v1",
}

SHAPE_IDS = ["S01", "S02", "M01", "M02", "M03", "M04", "L01", "L02", "L03", "L04"]
ARM_ORDER = ("full_isa_pmc", "wall_only", "blind_hip", "single_agent")
# Student t critical values for two-sided 95% CI (df = n - 1)
T_CRIT_95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _geomean(values: Sequence[float]) -> float | None:
    vals = [float(v) for v in values if v is not None and float(v) > 0.0]
    if not vals:
        return None
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def compute_prefix_geomean_vs_c0(trajectory: Mapping[str, Any], max_round: int) -> float:
    """Replay kept promotions at round <= max_round to compute exact equal-budget vs c0 geomean."""
    final_metrics = (trajectory.get("final_eval") or {}).get("final_metrics") or {}
    shape_ids: list[str] = list(final_metrics.keys())
    if not shape_ids:
        seen: list[str] = []
        for rec in trajectory.get("rounds") or []:
            for att in rec.get("attempts") or []:
                for sid in (att.get("min_speedups_vs_g0") or {}).keys():
                    if sid not in seen:
                        seen.append(str(sid))
        shape_ids = seen or list(SHAPE_IDS)

    shape_sp: dict[str, float] = {str(sid): 1.0 for sid in shape_ids}
    for rec in trajectory.get("rounds") or []:
        if int(rec.get("round", 0)) > int(max_round):
            continue
        for att in rec.get("attempts") or []:
            if not att.get("kept"):
                continue
            eff_map = att.get("min_speedups_vs_g0") or {}
            if not eff_map:
                continue
            eff_geo = float(att.get("regime_geomean_vs_g0") or _geomean(list(eff_map.values())) or 1.0)
            cur_geo = _geomean([shape_sp.get(str(sid), 1.0) for sid in eff_map]) or 1.0
            if att.get("min_speedups_vs_parent"):
                ok = float(att.get("regime_geomean_vs_parent") or 0.0) > 1.005 and eff_geo > cur_geo * 1.005
            else:
                ok = eff_geo > cur_geo * 1.005
            if ok:
                for sid, sp in eff_map.items():
                    if float(sp) > 0.0:
                        shape_sp[str(sid)] = float(sp)
    return round(_geomean(list(shape_sp.values())) or 1.0, 4)


V7_PRIOR_OPS = (
    "add_relu_fp16_v1",
    "silu_fp16_dev_v1",
    "swiglu_fp16_v1",
    "reduce_sum_v1",
    "softmax_v1",
    "rmsnorm_v1",
    "layernorm_compat_v1",
    "residual_rmsnorm_v1",
    "matmul_v1",
    "matmul_bias_silu_v1",
)
V7_SINGLE_PREFIX_ROUNDS = {
    "add_relu_fp16_v1": 8,
    "reduce_sum_v1": 9,
}


def _collect_v7_pilot_runs(root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Collect archived HIP-Forge v7 dual-model prior & single-regime runs."""
    base = root / "results/hip_v7_core_slots_20261226"
    groups = ("qwen38_prior", "gpt62sol_prior", "qwen38_single", "gpt62sol_single")
    out: dict[str, dict[str, dict[str, Any]]] = {g: {} for g in groups}
    if not base.is_dir():
        return out
    for g in groups:
        gdir = base / g
        if not gdir.is_dir():
            continue
        for tk, _ in OP_ORDER:
            p = next(
                (c for c in (gdir / tk / "full_isa_pmc/trajectory.json", gdir / tk / "trajectory.json") if c.is_file()),
                None,
            )
            if p is None:
                continue
            tj = _load_json(p)
            out[g][tk] = {
                "summary": tj["summary"],
                "cost_ledger": tj["cost_ledger"],
                "plan": tj.get("plan", {}),
                "generation": tj.get("generation"),
                "holdout": (tj.get("final_eval") or {}).get("holdout") or {},
                "custom_splits": (tj.get("portfolio") or {}).get("custom_splits") or [],
                "equal_round_prefix_vs_c0": None,
                "equal_round_target": None,
                "source": str(p.relative_to(root)).replace("\\", "/"),
                "_raw_trajectory": tj,
            }
    # Derive equal-round prefix dynamically from matching prior run's plan.rounds (fallback to V7_SINGLE_PREFIX_ROUNDS)
    for p_grp_name, s_grp_name in (("qwen38_prior", "qwen38_single"), ("gpt62sol_prior", "gpt62sol_single")):
        p_grp = out.get(p_grp_name) or {}
        s_grp = out.get(s_grp_name) or {}
        for tk in set(p_grp) | set(s_grp):
            eq_r = int((p_grp.get(tk) or {}).get("plan", {}).get("rounds") or V7_SINGLE_PREFIX_ROUNDS.get(tk) or 0)
            if eq_r <= 0:
                continue
            for grp in (p_grp, s_grp):
                if tk in grp:
                    raw_tj = grp[tk]["_raw_trajectory"]
                    grp[tk]["equal_round_prefix_vs_c0"] = compute_prefix_geomean_vs_c0(raw_tj, eq_r)
                    grp[tk]["equal_round_target"] = eq_r
    for g in groups:
        for tk in out[g]:
            out[g][tk].pop("_raw_trajectory", None)
    return out


def _resolve_oracle_dirs(root: Path, overrides: dict[str, str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for tk, _ in OP_ORDER:
        rel = overrides.get(tk) or ORACLE_OP_PATHS[tk]
        out[tk] = root / rel
    return out


def _collect_agent_full_ops(root: Path) -> dict[str, dict[str, Any]]:
    """Collect the primary live `Qwen3.8-Flash-Next` `full_isa_pmc` trajectory for each operator."""
    found: dict[str, dict[str, Any]] = {}
    search_candidates: list[tuple[str, Path]] = [
        ("reduce_sum_v1", root / "results/hip_skeleton_ablation_20261223/reduce_sum_v1/full_isa_pmc/trajectory.json"),
        ("layernorm_compat_v1", root / "results/hip_skeleton_ablation_20261223/layernorm_compat_v1/full_isa_pmc/trajectory.json"),
        ("matmul_bias_silu_v1", root / "results/hip_skeleton_ablation_20261224/matmul_bias_silu_v1/full_isa_pmc/trajectory.json"),
    ]
    v4_dir = root / "results/hip_v4_agent_10op_20261224"
    for tk, _ in OP_ORDER:
        search_candidates.append((tk, v4_dir / tk / "full_isa_pmc/trajectory.json"))
        search_candidates.append((tk, v4_dir / tk / "trajectory.json"))
    for tk, path in search_candidates:
        if path.is_file():
            tj = _load_json(path)
            found[tk] = {
                "summary": tj["summary"],
                "cost_ledger": tj["cost_ledger"],
                "plan": tj.get("plan", {}),
                "custom_splits": (tj.get("portfolio") or {}).get("custom_splits") or [],
                "source": str(path.relative_to(root)).replace("\\", "/"),
            }
    return found


def _collect_dir_ops(root: Path, rel_dir: str) -> dict[str, dict[str, Any]]:
    """Collect archived `full_isa_pmc/trajectory.json` runs under a results directory."""
    found: dict[str, dict[str, Any]] = {}
    base = root / rel_dir
    if not base.is_dir():
        return found
    for tk, _ in OP_ORDER:
        p = base / tk / "full_isa_pmc/trajectory.json"
        if p.is_file():
            tj = _load_json(p)
            found[tk] = {
                "summary": tj["summary"],
                "cost_ledger": tj["cost_ledger"],
                "plan": tj.get("plan", {}),
                "generation": tj.get("generation"),
                "holdout": (tj.get("final_eval") or {}).get("holdout") or {},
                "custom_splits": (tj.get("portfolio") or {}).get("custom_splits") or [],
                "source": str(p.relative_to(root)).replace("\\", "/"),
            }
    return found


def _collect_ablation_repeats(root: Path) -> list[dict[str, Any]]:
    """Collect single-run and multi-seed (`N>=2`) 4-arm ablation suites for core operators."""
    specs = [
        (
            "reduce_sum_v1",
            "ReduceSum",
            [
                root / "results/hip_skeleton_ablation_20261223/reduce_sum_v1",
                root / "results/hip_v4_ablation_repeats_20261224/reduce_sum_v1/rep2",
                root / "results/hip_v4_ablation_repeats_20261224/reduce_sum_v1/rep3",
            ],
        ),
        (
            "layernorm_compat_v1",
            "LayerNorm",
            [
                root / "results/hip_skeleton_ablation_20261223/layernorm_compat_v1",
                root / "results/hip_v4_ablation_repeats_20261224/layernorm_compat_v1/rep2",
                root / "results/hip_v4_ablation_repeats_20261224/layernorm_compat_v1/rep3",
            ],
        ),
        (
            "matmul_bias_silu_v1",
            "MM+Bias+SiLU",
            [
                root / "results/hip_skeleton_ablation_20261224/matmul_bias_silu_v1",
                root / "results/hip_v4_ablation_repeats_20261224/matmul_bias_silu_v1/rep2",
                root / "results/hip_v4_ablation_repeats_20261224/matmul_bias_silu_v1/rep3",
            ],
        ),
    ]
    out: list[dict[str, Any]] = []
    for tk, label, dirs in specs:
        arms: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_ORDER}
        for d in dirs:
            if not d.is_dir():
                continue
            for arm in ARM_ORDER:
                cands = [d / arm / "trajectory.json"]
                if tk == "reduce_sum_v1" and arm == "single_agent":
                    cands.insert(0, d / "single_agent_v31/trajectory.json")
                fp = next((c for c in cands if c.is_file()), None)
                if fp is not None:
                    tj = _load_json(fp)
                    arms[arm].append({
                        "summary": tj["summary"],
                        "cost_ledger": tj["cost_ledger"],
                        "seed": (tj.get("plan") or {}).get("seed"),
                        "source": str(fp.relative_to(root)).replace("\\", "/"),
                    })
        if any(arms.values()):
            agg: dict[str, dict[str, Any]] = {}
            for arm, runs in arms.items():
                if not runs:
                    continue
                passes = [float(r["summary"]["pass_1_5x_opt"]) for r in runs]
                geos = [float(r["summary"]["geomean_vs_g0"]) for r in runs]
                pts = [float(r["summary"]["geomean_opt_vs_pytorch"]) for r in runs]
                n = len(runs)
                p_std = statistics.stdev(passes) if n >= 2 else 0.0
                g_std = statistics.stdev(geos) if n >= 2 else 0.0
                tcrit = T_CRIT_95.get(n, 1.96)
                agg[arm] = {
                    "n": n,
                    "runs": runs,
                    "pass_mean": round(statistics.mean(passes), 2),
                    "pass_std": round(p_std, 2),
                    "pass_ci95": round(tcrit * p_std / math.sqrt(n), 2) if n >= 2 else 0.0,
                    "pass_min": int(min(passes)),
                    "pass_max": int(max(passes)),
                    "g0_mean": round(statistics.mean(geos), 4),
                    "g0_std": round(g_std, 4),
                    "g0_ci95": round(tcrit * g_std / math.sqrt(n), 4) if n >= 2 else 0.0,
                    "g0_min": round(min(geos), 4),
                    "g0_max": round(max(geos), 4),
                    "pt_mean": round(statistics.mean(pts), 4),
                }
            out.append({"task_key": tk, "label": label, "arms": agg})
    return out


def generate_summary(root: Path, out_dir: Path, overrides: dict[str, str]) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    oracle_dirs = _resolve_oracle_dirs(root, overrides)
    oracle_records: list[dict[str, Any]] = []
    for tk, label in OP_ORDER:
        p = oracle_dirs[tk] / "deep_opt_result.json"
        if not p.is_file():
            raise FileNotFoundError(f"missing {p}")
        oracle_records.append({"task_key": tk, "label": label, "path": p, "data": _load_json(p)})

    agent_ops = _collect_agent_full_ops(root)
    ablations = _collect_ablation_repeats(root)
    v6_ops = _collect_dir_ops(root, "results/hip_v6_unified_from_scratch_20261224")
    v61_ops = _collect_dir_ops(root, "results/hip_v6_1_pareto_cooldown_20261225")
    v62_ops = _collect_dir_ops(root, "results/hip_v6_2_targeted_fixes_20261225")
    v63_gpt_ops = _collect_dir_ops(root, "results/hip_v6_3_gpt62sol_high_20261225")
    v7_runs = _collect_v7_pilot_runs(root)
    v51_ops = _collect_dir_ops(root, "results/hip_v5_1_slot_triggered_20261224")

    # Figure 1: Primary comparison — Live Qwen3.8 Agent vs NO-LLM Oracle Ceiling (vs PyTorch FP32 ref & vs G0)
    labels = [r["label"] for r in oracle_records]
    g0_pt = [float(r["data"]["summary"]["geomean_g0_vs_pytorch"]) for r in oracle_records]
    oracle_pt = [float(r["data"]["summary"]["geomean_opt_vs_pytorch"]) for r in oracle_records]
    agent_pt = [
        float(agent_ops[r["task_key"]]["summary"]["geomean_opt_vs_pytorch"]) if r["task_key"] in agent_ops else float("nan")
        for r in oracle_records
    ]

    x = np.arange(len(labels))
    w = 0.27
    fig, ax = plt.subplots(figsize=(12.8, 5.4), dpi=300)
    ax.bar(x - w, g0_pt, width=w, color="#94a3b8", label="Frozen G0 vs PyTorch FP32 Ref")
    b_ag = ax.bar(x, [0 if math.isnan(v) else v for v in agent_pt], width=w, color="#0f766e", label="Live Qwen3.8 Agent (full_isa_pmc) vs PT")
    b_or = ax.bar(x + w, oracle_pt, width=w, color="#1d4ed8", alpha=0.82, hatch="//", label="Oracle Ceiling (NO LLM Sweep) vs PT")
    ax.axhline(1.5, color="#dc2626", linestyle="--", linewidth=1.2, label="1.5x Target Threshold")
    ax.set_yscale("log")
    ax.set_ylim(0.2, 42.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=9.5)
    ax.set_ylabel("Geometric Mean Speedup vs PyTorch FP32 Ref (log)", fontsize=10.2)
    ax.set_title("BW1000 (gfx936): Live Qwen3.8 Agent vs NO-LLM Oracle Ceiling (formal_performance_eligible=false)", fontsize=11.2, fontweight="bold")
    ax.grid(axis="y", which="both", linestyle=":", alpha=0.45)
    for bar, v in zip(b_ag, agent_pt):
        if not math.isnan(v):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.05, f"{v:.2f}x", ha="center", va="bottom", fontsize=6.8, rotation=90)
    for bar, v in zip(b_or, oracle_pt):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.05, f"{v:.2f}x", ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax.legend(loc="upper left", ncol=2, fontsize=8.4, frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_agent_vs_oracle.png", dpi=300)
    fig.savefig(out_dir / "fig1_agent_vs_oracle.svg")
    plt.close(fig)

    # Figure 2: NO-LLM Oracle 100-shape ceiling heatmap (explicitly labeled as Oracle Ceiling!)
    mat = np.zeros((len(oracle_records), len(SHAPE_IDS)), dtype=float)
    for i, r in enumerate(oracle_records):
        by_sid = {row["shape_id"]: row for row in r["data"]["ten_shape_table"]}
        for j, sid in enumerate(SHAPE_IDS):
            mat[i, j] = float(by_sid[sid]["opt_vs_pytorch"])

    log_mat = np.log2(np.clip(mat, 0.5, 32.0))
    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=300)
    im = ax.imshow(log_mat, aspect="auto", cmap="YlGnBu", vmin=-0.5, vmax=4.2)
    ax.set_xticks(np.arange(len(SHAPE_IDS)))
    ax.set_xticklabels(SHAPE_IDS, fontsize=9.5)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=9.5)
    for i in range(len(oracle_records)):
        for j in range(len(SHAPE_IDS)):
            v = mat[i, j]
            color = "white" if log_mat[i, j] > 2.3 else "#0f172a"
            marker = "" if v >= 1.5 else "*"
            ax.text(j, i, f"{v:.2f}x{marker}", ha="center", va="center", fontsize=7.6, color=color, fontweight="bold" if v >= 1.5 else "normal")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("log2(Speedup vs PyTorch FP32 Ref)", fontsize=9.5)
    ax.set_title("NO-LLM Oracle Ceiling: 100-Shape Matrix vs PyTorch FP32 Ref (* indicates < 1.5x)", fontsize=11.3, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_oracle_100shape_heatmap.png", dpi=300)
    fig.savefig(out_dir / "fig2_oracle_100shape_heatmap.svg")
    plt.close(fig)

    # Figure 3: Qwen3.8 4-arm ablation (mean + std error bar when N>=2)
    if ablations:
        arm_colors = {"full_isa_pmc": "#0f766e", "wall_only": "#2563eb", "blind_hip": "#d97706", "single_agent": "#64748b"}
        max_n = max(a["n"] for ab in ablations for a in ab["arms"].values())
        fig, axes = plt.subplots(1, len(ablations), figsize=(4.7 * len(ablations), 4.4), dpi=300, squeeze=False)
        for ax, ab in zip(axes[0], ablations):
            vals, errs, geos, colors, names, ns = [], [], [], [], [], []
            for arm in ARM_ORDER:
                if arm in ab["arms"]:
                    st = ab["arms"][arm]
                    vals.append(st["pass_mean"])
                    errs.append(st["pass_std"] if st["n"] >= 2 else 0.0)
                    geos.append(st["g0_mean"])
                    colors.append(arm_colors[arm])
                    names.append(arm)
                    ns.append(st["n"])
            xp = np.arange(len(names))
            bars = ax.bar(xp, vals, yerr=errs if any(e > 0 for e in errs) else None, capsize=4, color=colors, width=0.62)
            ax.set_ylim(0, 12.2)
            ax.set_xticks(xp)
            ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
            ax.set_ylabel("Shapes >= 1.5x vs PyTorch (of 10)", fontsize=9)
            n_tag = f"N={min(ns)}" if min(ns) == max(ns) else f"N={min(ns)}..{max(ns)}"
            ax.set_title(f"{ab['label']} (4 rounds, {n_tag})", fontsize=10.5, fontweight="bold")
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            for bar, v, e, g in zip(bars, vals, errs, geos):
                y_txt = v + (e if e > 0 else 0.0) + 0.28
                lbl = f"{v:.1f}/10\n({g:.2f}x)" if e > 0 else f"{int(round(v))}/10\n({g:.2f}x)"
                ax.text(bar.get_x() + bar.get_width() / 2.0, y_txt, lbl, ha="center", va="bottom", fontsize=7.4)
        subtitle = "error bars = +/-1 std across repeats" if max_n >= 2 else "single seed per arm"
        fig.suptitle(f"Live Qwen3.8-Flash-Next Equal-Budget Ablation (BW1000, {subtitle})", fontsize=11.3, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_dir / "fig3_qwen38_ablation.png", dpi=300)
        fig.savefig(out_dir / "fig3_qwen38_ablation.svg")
        plt.close(fig)

    # Figure 4: HIP-Forge v6 Unified From-Scratch Native HIP (c0 -> Opt vs NO-LLM Oracle Ceiling)
    if v6_ops:
        v6_keys = [tk for tk, _ in OP_ORDER if tk in v6_ops]
        v6_labels = [dict(OP_ORDER)[tk] for tk in v6_keys]
        c0_pt = [float(v6_ops[tk]["summary"].get("geomean_g0_vs_pytorch") or 0.0) for tk in v6_keys]
        v6_pt = [float(v6_ops[tk]["summary"].get("geomean_opt_vs_pytorch") or 0.0) for tk in v6_keys]
        or_map = {r["task_key"]: float(r["data"]["summary"]["geomean_opt_vs_pytorch"]) for r in oracle_records}
        v6_or = [or_map[tk] for tk in v6_keys]

        xv = np.arange(len(v6_keys))
        wv = 0.27
        fig, ax = plt.subplots(figsize=(max(7.5, 1.25 * len(v6_keys)), 5.0), dpi=300)
        b0 = ax.bar(xv - wv, [max(v, 0.05) for v in c0_pt], width=wv, color="#94a3b8", label="Round-0 Generated HIP (c0) vs PT")
        b1 = ax.bar(xv, [max(v, 0.05) for v in v6_pt], width=wv, color="#0f766e", label="HIP-Forge v6 Unified Opt vs PT")
        b2 = ax.bar(xv + wv, v6_or, width=wv, color="#1d4ed8", alpha=0.82, hatch="//", label="Oracle Ceiling (NO LLM) vs PT")
        ax.axhline(1.5, color="#dc2626", linestyle="--", linewidth=1.2, label="1.5x Target Threshold")
        ax.set_yscale("log")
        ax.set_ylim(0.15, 42.0)
        ax.set_xticks(xv)
        ax.set_xticklabels(v6_labels, rotation=20, ha="right", fontsize=9.5)
        ax.set_ylabel("Geometric Mean Speedup vs PyTorch FP32 Ref (log)", fontsize=10.0)
        ax.set_title(f"HIP-Forge v6 Unified From-Scratch Native HIP ({len(v6_keys)}/10 Ops, Zero TileLang G0)", fontsize=11.0, fontweight="bold")
        ax.grid(axis="y", which="both", linestyle=":", alpha=0.45)
        for bar, v in zip(b0, c0_pt):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.05, f"{v:.2f}x", ha="center", va="bottom", fontsize=6.8, rotation=90)
        for bar, v in zip(b1, v6_pt):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.05, f"{v:.2f}x", ha="center", va="bottom", fontsize=6.8, rotation=90)
        for bar, v in zip(b2, v6_or):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.05, f"{v:.2f}x", ha="center", va="bottom", fontsize=6.8, rotation=90)
        ax.legend(loc="upper left", ncol=2, fontsize=8.2, frameon=True)
        fig.tight_layout()
        fig.savefig(out_dir / "fig4_v6_unified_from_scratch.png", dpi=300)
        fig.savefig(out_dir / "fig4_v6_unified_from_scratch.svg")
        plt.close(fig)

    # Render Markdown report with strict Agent vs Oracle separation
    tot_or_g0 = sum(int(r["data"]["summary"]["pass_1_5x_g0"]) for r in oracle_records)
    tot_or_opt = sum(int(r["data"]["summary"]["pass_1_5x_opt"]) for r in oracle_records)
    tot_ag_g0 = sum(int(agent_ops[tk]["summary"]["pass_1_5x_g0"]) for tk, _ in OP_ORDER if tk in agent_ops)
    tot_ag_opt = sum(int(agent_ops[tk]["summary"]["pass_1_5x_opt"]) for tk, _ in OP_ORDER if tk in agent_ops)
    ag_cov = len(agent_ops)

    lines = [
        "# BW1000 (`gfx936`) 多形状原生 HIP 优化系统 (`HIP-Forge`) 汇总报告",
        "",
        "> **口径与归属声明**：所有性能数据均为开发评测（`formal_performance_eligible=false`），同卡绑定物理 PCI 并通过 `2 A/A + 3 A/B` 保守确认。`Opt / G0` 与 `Opt / PyTorch FP32 ref` 严格分离，零 `==` 形状特判。",
        "> **严格区分两类结果**：**第一节**为真正由在线 `Qwen3.8-Flash-Next` 多角色 Agent 决策产出的收益；**第二节**为**无 LLM 参与**的参数化原语枚举上限（Oracle / Upper Bound），仅作硬件空间参照，**不得混标为 Agent 收益**。",
        "",
        f"## 1. 在线 `Qwen3.8-Flash-Next` 多角色 Agent 实测收益（已覆盖 **`{ag_cov}/10`** 算子，达标 **`{tot_ag_g0}/{ag_cov*10} → {tot_ag_opt}/{ag_cov*10}`** `>=1.5x vs PT`）",
        "",
        "| # | 算子 | 版本 / 轮次 | `>=1.5x vs PT` | Agent `vs G0` | Agent `vs PT`（`G0 → Opt`） | `Skel/Custom(晋升)` | Splits | 相对 Oracle（`vs G0`） |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    oracle_by_tk = {r["task_key"]: r["data"] for r in oracle_records}
    for idx, (tk, _) in enumerate(OP_ORDER, 1):
        or_g0 = float(oracle_by_tk[tk]["summary"]["geomean_vs_g0"])
        if tk not in agent_ops:
            lines.append(f"| {idx} | `{tk}` | *待运行* | — | — | — | — | — | Oracle `{or_g0:.4f}x` |")
            continue
        ao = agent_ops[tk]
        sm = ao["summary"]
        ld = ao["cost_ledger"]
        pl = ao["plan"]
        ver = pl.get("system", "v3").replace("hip_skeleton_agent_", "")
        ag_g0 = float(sm["geomean_vs_g0"])
        # Ratio of log-gain or direct speedup ratio vs Oracle
        ratio_pct = (ag_g0 / or_g0) * 100.0 if or_g0 > 0 else 0.0
        ch_prom = ld.get("custom_hip_promoted", 0)
        sp_cnt = len(ao.get("custom_splits") or [])
        lines.append(
            f"| {idx} | `{tk}` | `{ver}` / `{pl.get('rounds', '?')}R` "
            f"| `{sm['pass_1_5x_g0']}/10 → {sm['pass_1_5x_opt']}/10` "
            f"| **`{ag_g0:.4f}x`** "
            f"| `{sm['geomean_g0_vs_pytorch']:.4f}x → {sm['geomean_opt_vs_pytorch']:.4f}x` "
            f"| `{ld['skeleton_attempts']}/{ld['custom_hip_attempts']}({ch_prom})` "
            f"| `{sp_cnt}` "
            f"| `{ratio_pct:.1f}%`（Oracle `{or_g0:.2f}x`） |"
        )

    lines += [
        "",
        "![Live Qwen3.8 Agent vs NO-LLM Oracle Ceiling](fig1_agent_vs_oracle.png)",
        "",
        "### 1.1 三核心算子等预算四臂消融与多重复统计（`HIP-Forge v3`，`Qwen3.8-Flash-Next`）",
        "",
    ]
    for ab in ablations:
        lines.append(f"#### `{ab['task_key']}`")
        lines.append("")
        lines.append("| 消融臂 | `N` | `>=1.5x vs PT`（mean ± std `[min, max]`） | Geomean `vs G0`（mean ± std / 95% CI） | Geomean `vs PT`（mean） |")
        lines.append("|---|---:|---|---|---:|")
        for arm in ARM_ORDER:
            if arm not in ab["arms"]:
                lines.append(f"| `{arm}` | 0 | — | — | — |")
                continue
            st = ab["arms"][arm]
            if st["n"] >= 2:
                p_str = f"`{st['pass_mean']:.2f} ± {st['pass_std']:.2f}` `[{st['pass_min']}, {st['pass_max']}]`"
                g_str = f"**`{st['g0_mean']:.4f} ± {st['g0_std']:.4f}x`**（CI±`{st['g0_ci95']:.4f}`）"
            else:
                r0 = st["runs"][0]["summary"]
                p_str = f"`{r0['pass_1_5x_g0']}/10 → {r0['pass_1_5x_opt']}/10`"
                g_str = f"**`{st['g0_mean']:.4f}x`**（单种子）"
            lines.append(f"| `{arm}` | {st['n']} | {p_str} | {g_str} | `{st['pt_mean']:.4f}x` |")
        lines.append("")

    if ablations:
        lines.append("![Qwen3.8 4-Arm Ablation](fig3_qwen38_ablation.png)")
        lines.append("")
        lines += [
            "> **协议与数据来源备注**：`rep1`（`v3`）未显式设置 `seed`/`temperature`（`reduce_sum_v1` 与 `layernorm_compat_v1` 为 `max_repairs=1`，`matmul_bias_silu_v1` 为 `max_repairs=2`）；`rep2`/`rep3`（`v4` 未启用 `--allow-custom-splits` 与 `--enable-patch-refine`）统一为 `max_repairs=2, temperature=0.2, seed=102/103`（`layernorm_compat_v1` Card 5、`reduce_sum_v1` Card 6、`matmul_bias_silu_v1` Card 7）。`swiglu_fp16_v1` 采用 Card 6 干净重跑（远端目录 `swiglu_fp16_v1_clean`），已排除此前受 Card 4 外部任务干扰的 `0.9481x` 废稿。表 1 的 `Splits` 列统计最终保留在 `portfolio.custom_splits` 中的拆分规则数。",
            "",
        ]

    if v6_ops:
        v6_pass_c0 = sum(int(v6_ops[tk]["summary"]["pass_1_5x_g0"]) for tk in v6_ops)
        v6_pass_opt = sum(int(v6_ops[tk]["summary"]["pass_1_5x_opt"]) for tk in v6_ops)
        v6_gen_ok = sum(1 for tk in v6_ops if (v6_ops[tk].get("generation") or {}).get("status") == "passed")
        lines += [
            f"### 1.2 `HIP-Forge v6` 纯原生 HIP 从零生成 + 多形状优化一体化闭环（已覆盖 **`{len(v6_ops)}/10`** 算子，Round-0 生成通过 **`{v6_gen_ok}/{len(v6_ops)}`**，达标 **`{v6_pass_c0}/{len(v6_ops)*10} → {v6_pass_opt}/{len(v6_ops)*10}`**，零 TileLang 冻结 G0）",
            "",
            "| # | 算子 | Round-0 生成 `c0` | `>=1.5x vs PT` (`c0 → Opt`) | 优化增益 (`vs c0`) | `vs PT` (`c0 → Opt`) | `Skel / Slot(晋升)` | 总请求 (`gen`/`dbg`) | 零调参 Holdout（纯 HIP） |",
            "|---:|---|---|---:|---:|---:|---:|---:|---|",
        ]
        for idx, (tk, _) in enumerate(OP_ORDER, 1):
            if tk not in v6_ops:
                lines.append(f"| {idx} | `{tk}` | *待运行* | — | — | — | — | — | — |")
                continue
            vo = v6_ops[tk]
            sm = vo["summary"]
            ld = vo["cost_ledger"]
            gen = vo.get("generation") or {}
            gen_txt = f"**{gen.get('status')}** (`att={gen.get('passed_attempt')}`)"
            ho = vo.get("holdout") or {}
            h_txt = "—"
            if ho.get("opt_metrics"):
                parts = []
                for sid in sorted(ho["opt_metrics"]):
                    gm = (ho.get("g0_metrics") or {}).get(sid, {})
                    om = ho["opt_metrics"][sid]
                    ratio = gm["g0_median_us"] / om["g0_median_us"] if gm.get("g0_median_us") and om.get("g0_median_us") else 1.0
                    parts.append(f"`{sid}`: `{om['vs_pytorch_speedup']:.2f}x PT` (`{ratio:.2f}x c0`)")
                h_txt = "；".join(parts)
            lines.append(
                f"| {idx} | `{tk}` | {gen_txt} "
                f"| `{sm['pass_1_5x_g0']}/10 → {sm['pass_1_5x_opt']}/10` "
                f"| **`{float(sm['geomean_vs_g0']):.4f}x`** "
                f"| `{float(sm['geomean_g0_vs_pytorch']):.4f}x → {float(sm['geomean_opt_vs_pytorch']):.4f}x` "
                f"| `{ld['skeleton_attempts']}/{ld.get('slot_patch_attempts', 0)}({ld.get('slot_patch_promoted', 0)})` "
                f"| `{ld['total_requests']}` (`{ld.get('gen_coder_requests',0)}+{ld.get('gen_debugger_requests',0)}` / `{ld['debugger_requests']}`) "
                f"| {h_txt} |"
            )
        lines += ["", "![HIP-Forge v6 Unified From-Scratch](fig4_v6_unified_from_scratch.png)", ""]

    if v61_ops:
        v61_pass_c0 = sum(int(v61_ops[tk]["summary"]["pass_1_5x_g0"]) for tk in v61_ops)
        v61_pass_opt = sum(int(v61_ops[tk]["summary"]["pass_1_5x_opt"]) for tk in v61_ops)
        v61_gen_ok = sum(1 for tk in v61_ops if (v61_ops[tk].get("generation") or {}).get("status") == "passed")
        tot_conf = sum(int(v61_ops[tk]["cost_ledger"].get("pareto_conflicts", 0)) for tk in v61_ops)
        tot_cool = sum(int(v61_ops[tk]["cost_ledger"].get("cooldown_redirects", 0)) for tk in v61_ops)
        tot_sp = sum(int(v61_ops[tk]["cost_ledger"].get("custom_splits_applied", 0)) for tk in v61_ops)
        lines += [
            f"### 1.2.1 `HIP-Forge v6.1` 双基线防退化 Gate 3 + L2/HBM 拆细 + 失败冷却 + 自适应轮次（已覆盖 **`{len(v61_ops)}/10`** 算子，Round-0 通过 **`{v61_gen_ok}/{len(v61_ops)}`**，达标 **`{v61_pass_c0}/{len(v61_ops)*10} → {v61_pass_opt}/{len(v61_ops)*10}`**，`conflicts={tot_conf}` / `splits={tot_sp}` / `cooldown={tot_cool}`）",
            "",
            "| # | 算子 | 自适应轮次 | `>=1.5x vs PT` (`c0 → Opt`) | 优化增益 (`vs c0`) | `vs PT` (`c0 → Opt`) | `Slot(晋升)` | `Splits / Conf / Cool` | 对比 `v6` (`vs PT`) |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for idx, (tk, _) in enumerate(OP_ORDER, 1):
            if tk not in v61_ops:
                lines.append(f"| {idx} | `{tk}` | — | — | — | — | — | — | — |")
                continue
            vo = v61_ops[tk]
            sm = vo["summary"]
            ld = vo["cost_ledger"]
            pl = vo["plan"]
            v6_pt_str = f"`{float(v6_ops[tk]['summary']['geomean_opt_vs_pytorch']):.2f}x` (`{v6_ops[tk]['summary']['pass_1_5x_opt']}/10`)" if tk in v6_ops else "—"
            lines.append(
                f"| {idx} | `{tk}` | `{pl.get('rounds', '?')}R` "
                f"| `{sm['pass_1_5x_g0']}/10 → {sm['pass_1_5x_opt']}/10` "
                f"| **`{float(sm['geomean_vs_g0']):.4f}x`** "
                f"| `{float(sm['geomean_g0_vs_pytorch']):.4f}x → {float(sm['geomean_opt_vs_pytorch']):.4f}x` "
                f"| `{ld.get('slot_patch_attempts', 0)}({ld.get('slot_patch_promoted', 0)})` "
                f"| `{ld.get('custom_splits_applied', 0)} / {ld.get('pareto_conflicts', 0)} / {ld.get('cooldown_redirects', 0)}` "
                f"| {v6_pt_str} |"
            )
        lines.append("")

    if v62_ops:
        lines += [
            f"### 1.2.2 `HIP-Forge v6.2` 三难算子定点修复验证（已覆盖 `{len(v62_ops)}` 算子：提示词去偏 + 高收益 `unstable` 严格重测 + 拆族补轮 + 达标缺口感知）",
            "",
            "| 算子 | 轮次 | `v6 → v6.1 → v6.2` 达标 | `v6.2` `vs c0` / `vs PT` | `Splits / Conf / Cool / Reconf` | 零调参 Holdout（纯 HIP） |",
            "|---|---:|---|---:|---:|---|",
        ]
        for tk, _ in OP_ORDER:
            if tk not in v62_ops:
                continue
            vo = v62_ops[tk]
            sm = vo["summary"]
            ld = vo["cost_ledger"]
            pl = vo["plan"]
            p6 = f"{v6_ops[tk]['summary']['pass_1_5x_opt']}/10" if tk in v6_ops else "—"
            p61 = f"{v61_ops[tk]['summary']['pass_1_5x_opt']}/10" if tk in v61_ops else "—"
            ho = vo.get("holdout") or {}
            h_txt = "—"
            if ho.get("opt_metrics"):
                parts = []
                for sid in sorted(ho["opt_metrics"]):
                    gm = (ho.get("g0_metrics") or {}).get(sid, {})
                    om = ho["opt_metrics"][sid]
                    ratio = gm["g0_median_us"] / om["g0_median_us"] if gm.get("g0_median_us") and om.get("g0_median_us") else 1.0
                    parts.append(f"`{sid}`: `{om['vs_pytorch_speedup']:.2f}x PT` (`{ratio:.2f}x c0`)")
                h_txt = "；".join(parts)
            lines.append(
                f"| `{tk}` | `{pl.get('rounds', '?')}R` "
                f"| `{p6} → {p61} →` **`{sm['pass_1_5x_opt']}/10`** "
                f"| **`{float(sm['geomean_vs_g0']):.4f}x`** / **`{float(sm['geomean_opt_vs_pytorch']):.4f}x`** "
                f"| `{ld.get('custom_splits_applied',0)} / {ld.get('pareto_conflicts',0)} / {ld.get('cooldown_redirects',0)} / {ld.get('gate3_reconfirm_retries',0)}` "
                f"| {h_txt} |"
            )
        lines.append("")

    if v63_gpt_ops:
        g_gen_ok = sum(1 for tk in v63_gpt_ops if (v63_gpt_ops[tk].get("generation") or {}).get("status") == "passed")
        g_att1 = sum(1 for tk in v63_gpt_ops if (v63_gpt_ops[tk].get("generation") or {}).get("passed_attempt") == 1)
        g_sa = sum(int(v63_gpt_ops[tk]["cost_ledger"].get("slot_patch_attempts", 0)) for tk in v63_gpt_ops)
        g_sp = sum(int(v63_gpt_ops[tk]["cost_ledger"].get("slot_patch_promoted", 0)) for tk in v63_gpt_ops)
        lines += [
            f"### 1.2.3 `HIP-Forge v6.3` 跨模型对照：`gpt-6.2-sol`（高推理，`/v1/responses`，无 `1.5x` 门槛 + 优化空间选组，**`{len(v63_gpt_ops)}/10 PASS`**，首试生成 `{g_att1}/10`，生成通过 `{g_gen_ok}/10`，`slot_patch={g_sp}/{g_sa}`）",
            "",
            "| # | 算子 | 轮次 | 首轮生成 | `vs c0` | `vs PT` (`c0 → Opt`) | `Slot(晋升)` | `Splits/Conf/Cool/Reconf` | 零调参 Holdout（纯 HIP） |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for idx, (tk, _) in enumerate(OP_ORDER, 1):
            if tk not in v63_gpt_ops:
                continue
            vo = v63_gpt_ops[tk]
            sm = vo["summary"]
            ld = vo["cost_ledger"]
            pl = vo["plan"]
            gen = vo.get("generation") or {}
            ho = vo.get("holdout") or {}
            h_txt = "—"
            if ho.get("opt_metrics"):
                parts = [f"`{sid}`: `{ho['opt_metrics'][sid]['vs_pytorch_speedup']:.2f}x PT`" for sid in sorted(ho["opt_metrics"])]
                h_txt = "；".join(parts)
            lines.append(
                f"| {idx} | `{tk}` | `{pl.get('rounds', '?')}R` | `att={gen.get('passed_attempt')}` "
                f"| **`{float(sm['geomean_vs_g0']):.4f}x`** "
                f"| `{float(sm['geomean_g0_vs_pytorch']):.4f}x → {float(sm['geomean_opt_vs_pytorch']):.4f}x` "
                f"| `{ld.get('slot_patch_attempts',0)}({ld.get('slot_patch_promoted',0)})` "
                f"| `{ld.get('custom_splits_applied',0)}/{ld.get('pareto_conflicts',0)}/{ld.get('cooldown_redirects',0)}/{ld.get('gate3_reconfirm_retries',0)}` "
                f"| {h_txt} |"
            )
        lines.append("")

    if any(v7_runs.values()):
        qp = v7_runs.get("qwen38_prior") or {}
        gp = v7_runs.get("gpt62sol_prior") or {}
        qs = v7_runs.get("qwen38_single") or {}
        gs = v7_runs.get("gpt62sol_single") or {}
        or_pt_map = {r["task_key"]: float(r["data"]["summary"]["geomean_opt_vs_pytorch"]) for r in oracle_records}

        def _fmt_holdout(ho: Mapping[str, Any]) -> str:
            if not ho.get("opt_metrics"):
                return "—"
            return "；".join(
                f"`{sid}`: `{ho['opt_metrics'][sid]['vs_pytorch_speedup']:.2f}x PT`"
                for sid in sorted(ho["opt_metrics"])
            )

        if qp or gp:
            lines += [
                "### 1.2.4 `HIP-Forge v7` 核心计算/访存槽位 + 分层动作门控 + 抖动重试保护（双模型对照 vs NO-LLM Oracle）",
                "",
                "| 算子 | 模型 | 轮次 | `vs c0` | `vs PT` (`c0 → Opt`) | `Core Slot (晋升/尝试)` | `Epi Slot` | `Jitter Spared` | `Oracle vs PT` (NO LLM) | `vs Oracle` | Holdout (`H01`/`H02`) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
            for tk in V7_PRIOR_OPS:
                for m_label, grp in (("Qwen3.8", qp), ("gpt-6.2-sol", gp)):
                    if tk not in grp:
                        continue
                    vo = grp[tk]
                    sm = vo["summary"]
                    ld = vo["cost_ledger"]
                    pl = vo["plan"]
                    opt_pt = float(sm["geomean_opt_vs_pytorch"])
                    or_pt = or_pt_map.get(tk, 0.0)
                    pct = f"`{opt_pt / or_pt * 100.0:.1f}%`" if or_pt > 0 else "—"
                    lines.append(
                        f"| `{tk}` | `{m_label}` | `{pl.get('rounds', '?')}R` "
                        f"| **`{float(sm['geomean_vs_g0']):.4f}x`** "
                        f"| `{float(sm['geomean_g0_vs_pytorch']):.4f}x → {opt_pt:.4f}x` "
                        f"| `{ld.get('core_slot_promoted', 0)}/{ld.get('core_slot_attempts', 0)}` "
                        f"| `{ld.get('epilogue_slot_promoted', 0)}/{ld.get('epilogue_slot_attempts', 0)}` "
                        f"| `{ld.get('jitter_spared_retries', 0)}` "
                        f"| `{or_pt:.4f}x` | {pct} | {_fmt_holdout(vo.get('holdout') or {})} |"
                    )
            lines.append("")

        if qs or gs:
            lines += [
                "#### 1.2.4b `HIP-Forge v7` 多形状自主分族对照（`--regime-mode single` vs `prior`，等轮次前缀 + 终点双口径）",
                "",
                "| 算子 | 模型 | 模式 | 轮次 | 自主分族数 | 等轮次前缀 `vs c0` | 终点 `vs c0` | 终点 `vs PT` | Holdout (`H01`/`H02`) |",
                "|---|---|---|---:|---:|---:|---:|---:|---|",
            ]
            for tk in ("add_relu_fp16_v1", "reduce_sum_v1"):
                for m_label, p_grp, s_grp in (("Qwen3.8", qp, qs), ("gpt-6.2-sol", gp, gs)):
                    for mode_lbl, grp in (("prior", p_grp), ("single", s_grp)):
                        if tk not in grp:
                            continue
                        vo = grp[tk]
                        sm = vo["summary"]
                        ld = vo["cost_ledger"]
                        pl = vo["plan"]
                        eq_r = vo.get("equal_round_target")
                        pref = vo.get("equal_round_prefix_vs_c0")
                        pref_str = f"`{pref:.4f}x` (@`{eq_r}R`)" if (pref is not None and eq_r) else "—"
                        lines.append(
                            f"| `{tk}` | `{m_label}` | `{mode_lbl}` | `{pl.get('rounds', '?')}R` "
                            f"| `{ld.get('custom_splits_applied', 0)}` "
                            f"| {pref_str} | **`{float(sm['geomean_vs_g0']):.4f}x`** "
                            f"| `{float(sm['geomean_opt_vs_pytorch']):.4f}x` "
                            f"| {_fmt_holdout(vo.get('holdout') or {})} |"
                        )
            lines.append("")

    if v51_ops:
        tot_sa = sum(int(v51_ops[tk]["cost_ledger"].get("slot_patch_attempts", 0)) for tk in v51_ops)
        tot_sp = sum(int(v51_ops[tk]["cost_ledger"].get("slot_patch_promoted", 0)) for tk in v51_ops)
        lines += [
            f"### 1.3 `HIP-Forge v5.1` 模板锚定 `@SLOT` 槽位补丁对照（`{len(v51_ops)}` 算子，槽位尝试 **`{tot_sa}`** 次、净晋升 **`{tot_sp}`** 次，对比 `v4 custom_hip_patch` `0/12`）",
            "",
            "| 算子 | `>=1.5x vs PT` | `vs G0` | `vs PT` (`G0 → Opt`) | `Skel / Slot(晋升)` | `Gate 0/1/2` |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for tk, _ in OP_ORDER:
            if tk not in v51_ops:
                continue
            vo = v51_ops[tk]
            sm = vo["summary"]
            ld = vo["cost_ledger"]
            lines.append(
                f"| `{tk}` | `{sm['pass_1_5x_g0']}/10 → {sm['pass_1_5x_opt']}/10` "
                f"| **`{float(sm['geomean_vs_g0']):.4f}x`** "
                f"| `{float(sm['geomean_g0_vs_pytorch']):.4f}x → {float(sm['geomean_opt_vs_pytorch']):.4f}x` "
                f"| `{ld['skeleton_attempts']}/{ld.get('slot_patch_attempts',0)}({ld.get('slot_patch_promoted',0)})` "
                f"| `{ld['gate0_failures']}/{ld['gate1_failures']}/{ld['gate2_failures']}` |"
            )
        lines.append("")

    lines += [
        f"## 2. 后端参数化原语枚举上限（**NO LLM / Oracle Ceiling**，仅供上限参照：`{tot_or_g0}/100 → {tot_or_opt}/100`）",
        "",
        "> 本节由确定性脚本 `scripts/hip_deep_optimize.py` 在 `optimization/hip_gfx936_library.py` 上执行枚举筛选并经 `2 A/A + 3 A/B` 确认得到，**未调用任何 LLM 或 Agent**。",
        "",
        "| # | 算子 | 卡 / PCI | `>=1.5x vs PT` | Oracle `vs G0` | Oracle `vs PT`（`G0 → Opt`） | 零调参 Holdout |",
        "|---:|---|---|---:|---:|---:|---|",
    ]
    for idx, r in enumerate(oracle_records, 1):
        d = r["data"]
        sm = d["summary"]
        h = d.get("holdout") or {}
        h_txt = "—"
        if h.get("opt_metrics"):
            parts = []
            for sid in sorted(h["opt_metrics"]):
                gm = h["g0_metrics"].get(sid, {})
                om = h["opt_metrics"][sid]
                parts.append(f"`{sid}`: `{om['vs_pytorch_speedup']:.3f}x PT` / `{gm['g0_median_us'] / om['g0_median_us']:.3f}x G0`")
            h_txt = "；".join(parts)
        lines.append(
            f"| {idx} | `{r['task_key']}` | Card {d['device_index']} (`{d['device_pci']}`) "
            f"| `{sm['pass_1_5x_g0']}/10 → {sm['pass_1_5x_opt']}/10` "
            f"| **`{sm['geomean_vs_g0']:.4f}x`** "
            f"| `{sm['geomean_g0_vs_pytorch']:.4f}x → {sm['geomean_opt_vs_pytorch']:.4f}x` | {h_txt} |"
        )

    lines += [
        "",
        "![NO-LLM Oracle Ceiling 100-Shape Heatmap](fig2_oracle_100shape_heatmap.png)",
        "",
    ]

    summary_obj = {
        "schema_version": 2,
        "formal_performance_eligible": False,
        "agent_operators_completed": ag_cov,
        "agent_pass_g0": tot_ag_g0,
        "agent_pass_opt": tot_ag_opt,
        "agent_operators": agent_ops,
        "ablations": ablations,
        "v6_unified_from_scratch": v6_ops,
        "v61_pareto_cooldown": v61_ops,
        "v62_targeted_fixes": v62_ops,
        "v63_gpt62sol_high": v63_gpt_ops,
        "v7_core_slots_pilot": v7_runs,
        "v51_slot_patch": v51_ops,
        "oracle_ceiling_no_llm": {
            "total_pass_g0": tot_or_g0,
            "total_pass_opt": tot_or_opt,
            "operators": {
                r["task_key"]: {
                    "summary": r["data"]["summary"],
                    "source": str(r["path"].relative_to(root)).replace("\\", "/"),
                }
                for r in oracle_records
            },
        },
    }
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary_obj


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".")
    p.add_argument("--out", default="results/hip_thesis_summary_20261224")
    p.add_argument("--override", action="append", default=[], help="task_key=relative_dir (oracle ceiling)")
    args = p.parse_args()
    overrides = dict(item.split("=", 1) for item in args.override if "=" in item)
    obj = generate_summary(Path(args.root).resolve(), Path(args.out).resolve(), overrides)
    print(
        f"Generated separated report: Agent={obj['agent_operators_completed']}/10 "
        f"({obj['agent_pass_g0']}->{obj['agent_pass_opt']}), "
        f"Oracle(NO LLM)={obj['oracle_ceiling_no_llm']['total_pass_g0']}/100->{obj['oracle_ceiling_no_llm']['total_pass_opt']}/100"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
