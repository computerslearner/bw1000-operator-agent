"""P6 dynamic multi-card runner (Cards 3-7 probe, auto-excludes busy vLLM Card 3) and anti-cheat audit."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SHAPE_TOKENS = re.compile(r"\b(?:M0[1-4]|L0[1-4]|S0[12]|H0[12]|T0[1-3])\b")
NEW_CORE_FILES = (
    "optimization/hip_row_reduction.py",
    "optimization/hip_geometry_routing.py",
    "optimization/hip_feedback.py",
)
# Also scan the newly added functions in hip_gfx936_library.py.
PCI_FALLBACK_MAP = {
    4: "0000:a8:00.0",
    5: "0000:b8:00.0",
    6: "0000:bf:00.0",
    7: "0000:cf:00.0",
}


def static_anti_cheat_scan(root: Path = ROOT) -> dict[str, Any]:
    """Verify new P1-P4 modules contain zero hardcoded shape IDs."""
    hits: list[dict[str, Any]] = []
    for rel in NEW_CORE_FILES:
        path = root / rel
        if not path.is_file():
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith('"""') or stripped.startswith("'"):
                continue
            found = FORBIDDEN_SHAPE_TOKENS.findall(line)
            if found:
                hits.append({"file": rel, "line": lineno, "tokens": found, "text": stripped[:100]})
    lib_path = root / "optimization/hip_gfx936_library.py"
    if lib_path.is_file():
        lines = lib_path.read_text(encoding="utf-8").splitlines()
        in_new = False
        for lineno, line in enumerate(lines, 1):
            if line.startswith("def _make_clamped_outer_tail_mmac_hip(") or line.startswith("def describe_capability_catalog("):
                in_new = True
            elif line.startswith("def describe_skeleton_for_task("):
                in_new = False
            if in_new and not line.strip().startswith("#"):
                found = FORBIDDEN_SHAPE_TOKENS.findall(line)
                if found:
                    hits.append({"file": "optimization/hip_gfx936_library.py", "line": lineno, "tokens": found, "text": line.strip()[:100]})
    return {"hits": hits, "clean": len(hits) == 0}


def probe_idle_cards(
    candidates: tuple[int, ...] = (3, 4, 5, 6, 7),
    *,
    min_free_gib: int = 40,
    max_busy_pct: float = 10.0,
    samples: int = 2,
    sample_gap_s: float = 1.0,
) -> dict[str, Any]:
    """Probe BW1000 cards 3-7 via rocm-smi; never allocate busy/vLLM cards (e.g. Card 3)."""
    records: list[dict[str, Any]] = []
    for s_idx in range(samples):
        proc = subprocess.run(
            ["rocm-smi", "--showuse", "--showmeminfo", "vram", "--json"],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"rocm-smi failed: {proc.stderr.strip()[:200]}")
        data = json.loads(proc.stdout)
        snap: dict[int, dict[str, float]] = {}
        for cid in candidates:
            info = data.get(f"card{cid}") or {}
            busy = float(info.get("GPU use (%)", info.get("HCU use (%)", 100.0)))
            if "vram Total Memory (MiB)" in info:
                tot_mib = float(info.get("vram Total Memory (MiB)", 0.0))
                used_mib = float(info.get("vram Total Used Memory (MiB)", tot_mib))
                free_gib = max(0.0, (tot_mib - used_mib) / 1024.0)
            else:
                tot_b = float(info.get("VRAM Total Memory (B)", 0.0))
                used_b = float(info.get("VRAM Total Used Memory (B)", tot_b))
                free_gib = max(0.0, (tot_b - used_b) / (1024 ** 3))
            snap[cid] = {"busy_pct": busy, "free_gib": round(free_gib, 2)}
        records.append(snap)
        if s_idx + 1 < samples:
            time.sleep(sample_gap_s)

    admitted: list[int] = []
    rejected: dict[int, str] = {}
    for cid in candidates:
        max_busy = max(r[cid]["busy_pct"] for r in records)
        min_free = min(r[cid]["free_gib"] for r in records)
        if min_free < min_free_gib:
            rejected[cid] = f"free_vram={min_free:.1f}GiB<{min_free_gib}GiB"
        elif max_busy > max_busy_pct:
            rejected[cid] = f"busy={max_busy:.1f}%>{max_busy_pct:.1f}%"
        else:
            admitted.append(cid)
    return {"admitted_cards": admitted, "rejected": rejected, "samples": records}


def _run_job(
    job: dict[str, Any],
    card: int,
    out_root: Path,
    *,
    model_url: str,
    model_name: str,
    catalog_seed: int,
    rounds: int,
    max_repairs: int,
    gen_max_repairs: int,
    max_llm_calls: int,
    max_total_tokens: int,
    max_wall_s: float,
    temperature: float,
    seed: int,
    timeout_s: float,
) -> dict[str, Any]:
    run_dir = out_root / f"{job['task']}__{job['arm']}__card{card}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "agent.hip_skeleton_agent", "run",
        "--task", job["task"],
        "--arm", job["arm"],
        "--card", str(card),
        "--cpu-affinity", "auto",
        "--model-url", model_url,
        "--model-name", model_name,
        "--wire-api", "chat",
        "--rounds", str(rounds),
        "--max-repairs", str(max_repairs),
        "--from-scratch",
        "--gen-max-repairs", str(gen_max_repairs),
        "--enable-slot-patch",
        "--allow-custom-splits",
        "--max-custom-splits", "2",
        "--capability-catalog-seed", str(catalog_seed),
        "--max-llm-calls", str(max_llm_calls),
        "--max-total-tokens", str(max_total_tokens),
        "--max-wall-s", str(max_wall_s),
        "--temperature", str(temperature),
        "--seed", str(seed),
        "--timeout-s", str(timeout_s),
        "--llm-retries", "2",
        "--max-tokens", "12288",
        "--gen-max-tokens", "12288",
        "--out", str(run_dir),
    ]
    if job["arm"] == "single_agent":
        cmd.append("--fair-single-agent")
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": str(ROOT),
        "HLK_FORBID_CTYPE_FALLBACK": "1",
        "TILELANG_DISABLE_CACHE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })
    env.pop("HIP_VISIBLE_DEVICES", None)
    env.pop("ROCR_VISIBLE_DEVICES", None)
    log_path = run_dir / "run.log"
    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    elapsed = round(time.monotonic() - t0, 2)
    traj_path = run_dir / "trajectory.json"
    summary = None
    ledger = None
    if traj_path.is_file():
        traj = json.loads(traj_path.read_text(encoding="utf-8"))
        summary = traj.get("summary")
        ledger = traj.get("cost_ledger")
    return {
        "task": job["task"],
        "arm": job["arm"],
        "card": card,
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "run_dir": str(run_dir),
        "summary": summary,
        "cost_ledger": ledger,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-only", action="store_true")
    parser.add_argument("--tasks", default="reduce_sum_v1,rmsnorm_v1,residual_rmsnorm_v1,matmul_v1")
    parser.add_argument("--arms", default="full_isa_pmc")
    parser.add_argument("--out", default="")
    parser.add_argument("--model-url", default="http://127.0.0.1:8003/v1")
    parser.add_argument("--model-name", default="Qwen3.8-Flash-Next")
    parser.add_argument("--catalog-seed", type=int, default=5107)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--max-repairs", type=int, default=1)
    parser.add_argument("--gen-max-repairs", type=int, default=3)
    parser.add_argument("--max-llm-calls", type=int, default=16)
    parser.add_argument("--max-total-tokens", type=int, default=96000)
    parser.add_argument("--max-wall-s", type=float, default=900.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=5107)
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--max-parallel", type=int, default=4)
    args = parser.parse_args()

    scan = static_anti_cheat_scan()
    print("STATIC_ANTI_CHEAT:", json.dumps(scan, ensure_ascii=False))
    if not scan["clean"]:
        return 2
    if args.scan_only:
        return 0

    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    probe = probe_idle_cards()
    (out_root / "card_probe.json").write_text(json.dumps(probe, indent=2) + "\n", encoding="utf-8")
    print("CARD_PROBE:", json.dumps({"admitted": probe["admitted_cards"], "rejected": probe["rejected"]}))
    cards = probe["admitted_cards"][: max(1, args.max_parallel)]
    if not cards:
        raise RuntimeError("No idle cards admitted in 3-7.")

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    jobs = [{"task": t, "arm": a} for t in tasks for a in arms]

    lock = threading.Lock()
    available = list(cards)
    cond = threading.Condition(lock)

    def worker(job: dict[str, Any]) -> dict[str, Any]:
        with cond:
            while not available:
                cond.wait()
            card = available.pop(0)
        try:
            print(f"[START] {job['task']} / {job['arm']} on card {card}", flush=True)
            res = _run_job(
                job, card, out_root,
                model_url=args.model_url, model_name=args.model_name,
                catalog_seed=args.catalog_seed, rounds=args.rounds,
                max_repairs=args.max_repairs, gen_max_repairs=args.gen_max_repairs,
                max_llm_calls=args.max_llm_calls, max_total_tokens=args.max_total_tokens,
                max_wall_s=args.max_wall_s, temperature=args.temperature,
                seed=args.seed, timeout_s=args.timeout_s,
            )
            print(f"[DONE] {job['task']} / {job['arm']} card={card} rc={res['returncode']} elapsed={res['elapsed_s']}s", flush=True)
            return res
        finally:
            with cond:
                available.append(card)
                cond.notify()

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cards)) as pool:
        results = list(pool.map(worker, jobs))
    summary = {
        "static_anti_cheat": scan,
        "card_probe": probe,
        "jobs": results,
        "formal_performance_eligible": False,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0 if all(r["returncode"] == 0 for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
