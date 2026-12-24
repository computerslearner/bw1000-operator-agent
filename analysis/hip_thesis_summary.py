"""Generate unified thesis Markdown report and 300-DPI matplotlib figures from archived JSON receipts.

Reads ONLY verified `deep_opt_result.json` and `trajectory.json` / `ablation_audit.json` files.
Strictly separates denominators (`vs G0` vs `vs PyTorch FP32 reference`) and marks
`formal_performance_eligible=false`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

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

DEFAULT_OP_PATHS: dict[str, str] = {
    "add_relu_fp16_v1": "results/hip_deep_opt_10op_20261223/add_relu_fp16_v1",
    "silu_fp16_dev_v1": "results/hip_deep_opt_10op_20261223/silu_fp16_dev_v1",
    "swiglu_fp16_v1": "results/hip_deep_opt_10op_20261223/swiglu_fp16_v1",
    "reduce_sum_v1": "results/hip_deep_opt_20261223/reduce_sum_v1_polish",
    "softmax_v1": "results/hip_deep_opt_10op_20261223/softmax_v1",
    "rmsnorm_v1": "results/hip_deep_opt_10op_20261223/rmsnorm_v1",
    "layernorm_compat_v1": "results/hip_deep_opt_20261223/layernorm_compat_v1",
    "residual_rmsnorm_v1": "results/hip_deep_opt_10op_20261223/residual_rmsnorm_v1",
    "matmul_v1": "results/hip_deep_opt_20261223/matmul_v1_v21",
    "matmul_bias_silu_v1": "results/hip_deep_opt_20261223/matmul_bias_silu_v1_v21",
}

SHAPE_IDS = ["S01", "S02", "M01", "M02", "M03", "M04", "L01", "L02", "L03", "L04"]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_op_dirs(root: Path, overrides: dict[str, str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for tk, _ in OP_ORDER:
        rel = overrides.get(tk) or DEFAULT_OP_PATHS[tk]
        # Prefer upgraded v3_hybrid (v2.2 + kmaj SK=1) or v2.2 matmul_bias_silu_v1 if present
        if tk == "matmul_bias_silu_v1" and tk not in overrides:
            for cand_rel in (
                "results/hip_deep_opt_v3_hybrid_20261224/matmul_bias_silu_v1",
                "results/hip_deep_opt_v22_20261224/matmul_bias_silu_v1",
            ):
                cand = root / cand_rel
                if (cand / "deep_opt_result.json").is_file():
                    out[tk] = cand
                    break
            if tk in out:
                continue
        out[tk] = root / rel
    return out


def _collect_ablations(root: Path) -> list[dict[str, Any]]:
    suites: list[tuple[str, str, Path]] = [
        ("reduce_sum_v1", "ReduceSum", root / "results/hip_skeleton_ablation_20261223/reduce_sum_v1"),
        ("layernorm_compat_v1", "LayerNorm", root / "results/hip_skeleton_ablation_20261223/layernorm_compat_v1"),
        ("matmul_bias_silu_v1", "MM+Bias+SiLU", root / "results/hip_skeleton_ablation_20261224/matmul_bias_silu_v1"),
    ]
    out: list[dict[str, Any]] = []
    for tk, label, path in suites:
        if not path.is_dir():
            continue
        arms_data: dict[str, dict[str, Any]] = {}
        for arm in ("full_isa_pmc", "wall_only", "blind_hip", "single_agent"):
            candidates = [path / arm / "trajectory.json"]
            if tk == "reduce_sum_v1" and arm == "single_agent":
                candidates.insert(0, path / "single_agent_v31" / "trajectory.json")
            found = next((c for c in candidates if c.is_file()), None)
            if found is not None:
                tj = _load_json(found)
                arms_data[arm] = {
                    "summary": tj["summary"],
                    "cost_ledger": tj["cost_ledger"],
                    "source": str(found.relative_to(root)).replace("\\", "/"),
                }
        if arms_data:
            out.append({"task_key": tk, "label": label, "arms": arms_data})
    return out


def generate_summary(root: Path, out_dir: Path, overrides: dict[str, str]) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    op_dirs = _resolve_op_dirs(root, overrides)
    records: list[dict[str, Any]] = []
    for tk, label in OP_ORDER:
        p = op_dirs[tk] / "deep_opt_result.json"
        if not p.is_file():
            raise FileNotFoundError(f"missing {p}")
        d = _load_json(p)
        records.append({"task_key": tk, "label": label, "path": p, "data": d})

    ablations = _collect_ablations(root)

    # Figure 1: 10-operator geomean speedups (vs G0 and G0->Opt vs PyTorch FP32 ref)
    labels = [r["label"] for r in records]
    vs_g0 = [float(r["data"]["summary"]["geomean_vs_g0"]) for r in records]
    g0_pt = [float(r["data"]["summary"]["geomean_g0_vs_pytorch"]) for r in records]
    opt_pt = [float(r["data"]["summary"]["geomean_opt_vs_pytorch"]) for r in records]

    x = np.arange(len(labels))
    w = 0.27
    fig, ax = plt.subplots(figsize=(12.5, 5.2), dpi=300)
    b1 = ax.bar(x - w, g0_pt, width=w, color="#94a3b8", label="Frozen G0 vs PyTorch FP32 Ref")
    b2 = ax.bar(x, opt_pt, width=w, color="#1d4ed8", label="HIP-Forge vs PyTorch FP32 Ref")
    b3 = ax.bar(x + w, vs_g0, width=w, color="#0f766e", label="HIP-Forge vs Frozen G0")
    ax.axhline(1.5, color="#dc2626", linestyle="--", linewidth=1.2, label="1.5x Target Threshold")
    ax.set_yscale("log")
    ax.set_ylim(0.2, 62.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=9.5)
    ax.set_ylabel("Geometric Mean Speedup (log scale)", fontsize=10.5)
    ax.set_title("BW1000 (gfx936) 10-Operator Native HIP Optimization (formal_performance_eligible=false)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", which="both", linestyle=":", alpha=0.45)
    for bar_group in (b2, b3):
        for bar in bar_group:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h * 1.04, f"{h:.2f}x", ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax.legend(loc="upper left", ncol=2, fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_10op_speedups.png", dpi=300)
    fig.savefig(out_dir / "fig1_10op_speedups.svg")
    plt.close(fig)

    # Figure 2: 10 x 10 speedup heatmap (Opt vs PyTorch FP32 Ref)
    mat = np.zeros((len(records), len(SHAPE_IDS)), dtype=float)
    for i, r in enumerate(records):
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
    for i in range(len(records)):
        for j in range(len(SHAPE_IDS)):
            v = mat[i, j]
            color = "white" if log_mat[i, j] > 2.3 else "#0f172a"
            marker = "" if v >= 1.5 else "*"
            ax.text(j, i, f"{v:.2f}x{marker}", ha="center", va="center", fontsize=7.6, color=color, fontweight="bold" if v >= 1.5 else "normal")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("log2(Speedup vs PyTorch FP32 Ref)", fontsize=9.5)
    ax.set_title("100-Shape Speedup Matrix vs PyTorch FP32 Ref (* indicates < 1.5x)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_100shape_heatmap.png", dpi=300)
    fig.savefig(out_dir / "fig2_100shape_heatmap.svg")
    plt.close(fig)

    # Figure 3: Qwen3.8 4-arm ablation (pass count & geomean vs G0)
    if ablations:
        arm_order = ["full_isa_pmc", "wall_only", "blind_hip", "single_agent"]
        arm_colors = {"full_isa_pmc": "#0f766e", "wall_only": "#2563eb", "blind_hip": "#d97706", "single_agent": "#64748b"}
        fig, axes = plt.subplots(1, len(ablations), figsize=(4.6 * len(ablations), 4.2), dpi=300, squeeze=False)
        for ax, ab in zip(axes[0], ablations):
            vals = []
            geos = []
            colors = []
            names = []
            for arm in arm_order:
                if arm in ab["arms"]:
                    sm = ab["arms"][arm]["summary"]
                    vals.append(int(sm["pass_1_5x_opt"]))
                    geos.append(float(sm["geomean_vs_g0"]))
                    colors.append(arm_colors[arm])
                    names.append(arm)
            xp = np.arange(len(names))
            bars = ax.bar(xp, vals, color=colors, width=0.62)
            ax.set_ylim(0, 11.8)
            ax.set_xticks(xp)
            ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
            ax.set_ylabel("Shapes >= 1.5x vs PyTorch (of 10)", fontsize=9)
            ax.set_title(f"{ab['label']} (4 rounds)", fontsize=10.5, fontweight="bold")
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            for bar, v, g in zip(bars, vals, geos):
                ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.25, f"{v}/10\n({g:.2f}x)", ha="center", va="bottom", fontsize=7.6)
        fig.suptitle("HIP-Forge v3 Live Qwen3.8-Flash-Next Equal-Budget Ablation (BW1000)", fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_dir / "fig3_qwen38_ablation.png", dpi=300)
        fig.savefig(out_dir / "fig3_qwen38_ablation.svg")
        plt.close(fig)

    # Render Markdown report
    tot_g0 = sum(int(r["data"]["summary"]["pass_1_5x_g0"]) for r in records)
    tot_opt = sum(int(r["data"]["summary"]["pass_1_5x_opt"]) for r in records)
    lines = [
        "# BW1000 (`gfx936`) 多形状原生 HIP 优化系统 (`HIP-Forge`) 汇总报告",
        "",
        "> **口径声明**：所有性能数据均为开发评测（`formal_performance_eligible=false`），同卡绑定物理 PCI 并通过 `2 A/A + 3 A/B` 保守确认。`Opt / G0` 与 `Opt / PT` 两套分母严格分离，零 `==` 形状特判。",
        "",
        f"## 1. 十算子百形状总览（**`{tot_g0}/100 → {tot_opt}/100`** `>= 1.5x vs PyTorch`）",
        "",
        "| # | 算子 | 卡 / PCI | `>=1.5x vs PT` | Geomean `vs G0` | Geomean `vs PT`（`G0 → Opt`） | 零调参 Holdout |",
        "|---:|---|---|---:|---:|---:|---|",
    ]
    for idx, r in enumerate(records, 1):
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
        "![10-Operator Speedups](fig1_10op_speedups.png)",
        "",
        "![100-Shape Heatmap](fig2_100shape_heatmap.png)",
        "",
        "## 2. 在线 `Qwen3.8-Flash-Next` 等预算四臂消融（`HIP-Forge v3`）",
        "",
    ]
    for ab in ablations:
        lines.append(f"### `{ab['task_key']}`")
        lines.append("")
        lines.append("| 消融臂 | `>=1.5x vs PT` | Geomean `vs G0` | Geomean `vs PT` | 晋升族 | 请求 (`Dbg`) | Tokens | Gate0/1/2 失败 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for arm in ("full_isa_pmc", "wall_only", "blind_hip", "single_agent"):
            if arm not in ab["arms"]:
                lines.append(f"| `{arm}` | *(未完成)* | — | — | — | — | — | — |")
                continue
            sm = ab["arms"][arm]["summary"]
            ld = ab["arms"][arm]["cost_ledger"]
            lines.append(
                f"| `{arm}` | `{sm['pass_1_5x_g0']}/10 → {sm['pass_1_5x_opt']}/10` "
                f"| **`{sm['geomean_vs_g0']}x`** | `{sm['geomean_g0_vs_pytorch']}x → {sm['geomean_opt_vs_pytorch']}x` "
                f"| {len(sm['promoted_regimes'])} | {ld['total_requests']} ({ld['debugger_requests']}) "
                f"| {ld['prompt_tokens'] + ld['completion_tokens']} "
                f"| {ld['gate0_failures']}/{ld['gate1_failures']}/{ld['gate2_failures']} |"
            )
        lines.append("")

    if ablations:
        lines.append("![Qwen3.8 4-Arm Ablation](fig3_qwen38_ablation.png)")
        lines.append("")

    # Compact machine-readable summary JSON
    summary_obj = {
        "schema_version": 1,
        "formal_performance_eligible": False,
        "total_pass_g0": tot_g0,
        "total_pass_opt": tot_opt,
        "operators": {
            r["task_key"]: {
                "summary": r["data"]["summary"],
                "source": str(r["path"].relative_to(root)).replace("\\", "/"),
            }
            for r in records
        },
        "ablations": ablations,
    }
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary_obj


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".")
    p.add_argument("--out", default="results/hip_thesis_summary_20261224")
    p.add_argument("--override", action="append", default=[], help="task_key=relative_dir")
    args = p.parse_args()
    overrides = dict(item.split("=", 1) for item in args.override if "=" in item)
    obj = generate_summary(Path(args.root).resolve(), Path(args.out).resolve(), overrides)
    print(f"Generated report & figures: {obj['total_pass_g0']}/100 -> {obj['total_pass_opt']}/100")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
