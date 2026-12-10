"""Tool schemas, state guards, evidence slicer, and GPU runner wrappers."""
from dataclasses import dataclass, field
import csv, hashlib, json, os, subprocess, sys, time
from pathlib import Path

from agent.backend import comparison_summary
from optimization.candidates import CandidateStore
from optimization.jobs import device_slot
from runner.contract import ROOT, report_run_id
from runner.device_pool import binding_environment, choose, scan
from runner.observation import digest
from harness.ledger import RunLedger
from harness.validator import validate_proposal_and_patch

TOOL_SCHEMAS = [
    {"type": "function", "function": {"name": "inspect_history_index", "description": "Read frozen task spec, parent source, device limits, budgets, and evidence_id index.", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "read_evidence_slice", "description": "Read slice of a registered evidence_id by json_key or line range.", "parameters": {"type": "object", "properties": {"evidence_id": {"type": "string"}, "json_key": {"type": "string"}, "start_line": {"type": "integer"}, "max_lines": {"type": "integer"}}, "required": ["evidence_id"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "collect_or_read_profile", "description": "Read cached hipprof kernel profile or collect 20-repeat hipprof trace on bound HCU card.", "parameters": {"type": "object", "properties": {"target": {"type": "string", "enum": ["parent", "candidate"]}, "shape_id": {"type": "string"}, "candidate_id": {"type": "string"}}, "required": ["target", "shape_id"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "run_aa_calibration", "description": "Evaluate parent baseline and run A/A self-comparison to freeze noise d and g=max(3%,3*d).", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "validate_and_test_patch", "description": "Pre-validate proposal fields, edits/unified_diff, and AST scope; register candidate and run all correctness gates.", "parameters": {"type": "object", "properties": {"hypothesis": {"type": "string"}, "expected_observation": {"type": "string"}, "falsification": {"type": "string"}, "unified_diff": {"type": "string"}, "edits": {"type": "array", "items": {"type": "object", "properties": {"target": {"type": "string"}, "replacement": {"type": "string"}}, "required": ["target", "replacement"], "additionalProperties": False}}, "block": {"type": "integer"}, "threads": {"type": "integer"}}, "required": ["hypothesis", "expected_observation", "falsification"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "run_paired_confirmation", "description": "Run screen + confirm-1 + confirm-2 paired processes for a gate-passed candidate_id against parent.", "parameters": {"type": "object", "properties": {"candidate_id": {"type": "string"}}, "required": ["candidate_id"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "finalize_decision", "description": "Finish run via archive_candidate (requires 3-window confirmed gain) or retain_parent.", "parameters": {"type": "object", "properties": {"action": {"type": "string", "enum": ["archive_candidate", "retain_parent"]}, "selected_candidate_id": {"type": "string"}, "stop_reason": {"type": "string"}}, "required": ["action", "stop_reason"], "additionalProperties": False}}},
]

def summarize_comparison_report(report: dict) -> dict:
    import math, statistics
    if report.get("status") != "diagnostic_measured":
        raise ValueError(f"normal comparison failed: status={report.get('status')}")
    rows = report["timing"]["shapes"]
    sel = report.get("shape_selection", "all")
    expected = {sel} if (sel and sel != "all") else set(report.get("full_shape_ids", [f"R{i:02}" for i in range(1, 9)]))
    if not expected or {r["shape_id"] for r in rows} != expected or len(rows) != len(expected):
        raise ValueError(f"comparison shape mismatch: got {[r['shape_id'] for r in rows]}, expected {sorted(expected)}")
    shapes = {}
    for row in rows:
        values = {}
        for name in ("reference", "candidate"):
            w = row[name]["wall_group_mean_us"]
            samples = w["samples_us"]
            if len(samples) != 15 or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in samples):
                raise ValueError("invalid normal-call samples")
            median = statistics.median(samples)
            q4 = statistics.quantiles(samples, n=4, method="inclusive")
            p90 = float(w["p90_us"]) if "p90_us" in w and isinstance(w["p90_us"], (int, float)) else statistics.quantiles(samples, n=10, method="inclusive")[8]
            values[name] = {"median_us": median, "p90_us": p90, "relative_iqr": (q4[2] - q4[0]) / median}
        shapes[row["shape_id"]] = {**values, "speedup": values["reference"]["median_us"] / values["candidate"]["median_us"]}
    return {
        "geomean_speedup": math.exp(sum(math.log(s["speedup"]) for s in shapes.values()) / len(shapes)),
        "worst_time_regression": max(1.0 / s["speedup"] - 1.0 for s in shapes.values()),
        "max_relative_iqr": max(s[n]["relative_iqr"] for s in shapes.values() for n in ("reference", "candidate")),
        "shapes": shapes,
    }

def extract_eval_failure_details(rep: Path | None) -> dict:
    if rep is None or not Path(rep).is_file():
        return {"status": "missing_report", "stage": "unknown", "error": "report.json was not written", "worker_log_path": None, "worker_log_tail": ""}
    doc = json.loads(Path(rep).read_text(encoding="utf-8"))
    proc = doc.get("process") or {}
    wpath = proc.get("log")
    wtail = ""
    if wpath and Path(wpath).is_file():
        lines = Path(wpath).read_text(encoding="utf-8", errors="replace").splitlines()
        wtail = "\n".join(lines[-25:])[:2000]
    return {
        "status": doc.get("status", "failed"),
        "stage": doc.get("stage", "unknown"),
        "error": str(doc.get("error") or ""),
        "worker_log_path": wpath,
        "worker_log_tail": wtail,
    }

def _classify_window(speedup: float, min_gain: float, rel_iqr: float, max_iqr: float = 0.10) -> str:
    if rel_iqr > max_iqr:
        return "unstable"
    if speedup >= 1.0 + min_gain:
        return "gain"
    if speedup <= 1.0 / (1.0 + min_gain):
        return "regression"
    return "tie"

@dataclass
class ManagedSessionState:
    out_dir: Path
    task_key: str
    parent_id: str
    pci: str
    shapes: tuple[str, ...]
    cpu_affinity: list[int]
    ledger: RunLedger
    device_limits_summary: dict = field(default_factory=dict)
    evidence_registry: dict[str, dict] = field(default_factory=dict)
    parent_eval_report: Path | None = None
    parent_plan: dict = field(default_factory=lambda: {"block": 256, "threads": 128})
    aa_calibration: dict | None = None
    candidates: dict[str, dict] = field(default_factory=dict)
    finished: bool = False
    final_decision: dict | None = None
    unit_test_mode: bool = False

    @classmethod
    def for_unit_test(cls, *, out_dir: Path, parent_id: str, shapes: tuple[str, ...], max_new_candidates: int = 2):
        out_dir.mkdir(parents=True, exist_ok=True)
        return cls(out_dir=out_dir, task_key="op02_f32_weekly_v2", parent_id=parent_id, pci="0000:9e:00.0", shapes=tuple(shapes), cpu_affinity=[100, 101, 102, 103], ledger=RunLedger(max_new_candidates=max_new_candidates), unit_test_mode=True)

    def register_evidence(self, evidence_id: str, path: Path, kind: str, summary: str) -> str:
        p = Path(path)
        self.evidence_registry[evidence_id] = {"evidence_id": evidence_id, "kind": kind, "path": str(p), "sha256": digest(p) if p.is_file() else None, "summary": summary}
        return evidence_id

    def _run_gpu_stage(self, label: str, module: str, args: list[str], cost_bucket: str) -> tuple[int, Path | None, Path]:
        if self.unit_test_mode:
            raise RuntimeError("GPU stage execution disabled in unit_test_mode")
        stages_root = self.out_dir / "stages"
        stages_root.mkdir(parents=True, exist_ok=True)
        directory = stages_root / label
        if directory.exists():
            directory = stages_root / f"{label}_{int(time.time()*1000)%100000}"
        directory.mkdir(parents=True, exist_ok=False)
        mapping = json.loads((ROOT / "env/device_mapping.json").read_bytes())["devices"]
        slot = ROOT / "results/source_optimization" / (".card-" + self.pci.replace(":", "_") + ".lock")
        t0 = time.time()
        with device_slot(slot, wait_seconds=60):
            fresh = scan(mapping, samples=5, interval=0.3)
            (directory / "window.json").write_text(json.dumps(fresh, indent=2) + "\n", encoding="utf-8")
            pinned = [x if x["pci_bus_id"] == self.pci else {**x, "samples": []} for x in fresh]
            row = choose(pinned, min_free_bytes=8 * 2**30, max_busy=10)
            env = binding_environment(row)
            env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT))
            run_id = report_run_id()
            command = [sys.executable, "-m", module, *args, "--run-id", run_id]
            meta = {"pci": self.pci, "runtime_index": row["runtime_index"], "kind": module, "command": command, "run_id": run_id, "cpu_affinity": list(self.cpu_affinity), "start": time.time()}
            receipt = directory / "receipt.json"
            receipt.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            with (directory / "command.log").open("w", encoding="utf-8") as log_fp:
                proc = subprocess.run(command, stdout=log_fp, stderr=subprocess.STDOUT, env=env, cwd=ROOT, timeout=480)
                if proc.returncode == 0 and module == "runner.profile":
                    prof_dir = ROOT / "reports/profiles" / run_id
                    subprocess.run([sys.executable, "-m", "runner.profile", "--analyze", str(prof_dir)], stdout=log_fp, stderr=subprocess.STDOUT, env=env, cwd=ROOT, check=True, timeout=90)
            choices = {"runner.evaluate": ("evaluations", "report.json"), "runner.compare": ("comparisons", "report.json"), "runner.profile": ("profiles", "analysis.json")}
            group, name = choices[module]
            report_path = ROOT / "reports" / group / run_id / name
            meta.update(rc=proc.returncode, end=time.time(), report=str(report_path), sha256=digest(report_path) if report_path.exists() else None)
            receipt.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        self.ledger.wall_costs_sec[cost_bucket] = self.ledger.wall_costs_sec.get(cost_bucket, 0.0) + (time.time() - t0)
        return proc.returncode, (report_path if report_path.exists() else None), directory

    def _ensure_parent_evaluated(self) -> Path:
        if self.parent_eval_report is not None and self.parent_eval_report.is_file():
            return self.parent_eval_report
        rc, rep, stage_dir = self._run_gpu_stage("eval_parent", "runner.evaluate", ["--task", self.task_key, "--candidate-id", self.parent_id, "--scope", "all", "--block", str(self.parent_plan["block"]), "--threads", str(self.parent_plan["threads"])], "evaluate_wall_sec")
        if rc != 0 or rep is None:
            raise RuntimeError(f"Parent evaluation failed (rc={rc}); see {stage_dir / 'command.log'}")
        self.parent_eval_report = rep
        self.register_evidence("parent_eval_report", rep, "evaluation_report", f"Same-card evaluation of parent {self.parent_id[:12]}")
        return rep

    def dispatch_tool(self, name: str, arguments: dict) -> dict:
        t0 = time.time()
        try:
            res = self._handle_tool(name, arguments or {})
        except Exception as exc:
            self.ledger.record_anomaly("format_errors", f"Tool {name} raised exception: {exc}")
            res = {"ok": False, "error": str(exc)}
        self.ledger.record_tool_event(name, arguments or {}, bool(res.get("ok")), time.time() - t0, json.dumps(res, ensure_ascii=False)[:380])
        return res

    def _handle_tool(self, name: str, args: dict) -> dict:
        if name == "inspect_history_index":
            parent = CandidateStore().load(self.parent_id)
            entry = parent.manifest["entry"]
            return {
                "ok": True, "task_key": self.task_key, "pci": self.pci, "target_shapes": list(self.shapes),
                "parent_id": self.parent_id, "parent_entry": entry, "parent_plan": dict(self.parent_plan),
                "parent_source": parent.files[entry].decode("utf-8"), "device_limits": self.device_limits_summary,
                "budgets": {"max_new_candidates": self.ledger.max_new_candidates, "candidates_used": len(self.candidates), "candidates_remaining": self.ledger.max_new_candidates - len(self.candidates), "max_tool_calls": self.ledger.max_tool_calls, "tool_calls_used": self.ledger.counts["tool_calls_total"]},
                "aa_calibrated": self.aa_calibration is not None,
                "evidence_index": [{"evidence_id": k, "kind": v["kind"], "summary": v["summary"], "sha256": v["sha256"]} for k, v in sorted(self.evidence_registry.items())],
            }

        if name == "read_evidence_slice":
            ev_id = args.get("evidence_id", "")
            if ev_id not in self.evidence_registry:
                return {"ok": False, "error": f"Unknown evidence_id {ev_id!r}. Call inspect_history_index."}
            path = Path(self.evidence_registry[ev_id]["path"])
            if not path.is_file():
                return {"ok": False, "error": f"Evidence file missing: {path}"}
            start_line = max(1, int(args.get("start_line") or 1))
            max_lines = min(120, max(1, int(args.get("max_lines") or 60)))
            json_key = args.get("json_key")
            text = path.read_text(encoding="utf-8", errors="replace")
            if json_key and path.suffix == ".json":
                doc = json.loads(text)
                if not isinstance(doc, dict) or json_key not in doc:
                    return {"ok": False, "error": f"json_key {json_key!r} not in {ev_id}; keys={sorted(doc.keys()) if isinstance(doc, dict) else []}"}
                sub_lines = json.dumps(doc[json_key], indent=2, ensure_ascii=False).splitlines()
                sliced = sub_lines[start_line - 1 : start_line - 1 + max_lines]
                return {"ok": True, "evidence_id": ev_id, "json_key": json_key, "total_lines": len(sub_lines), "line_range": [start_line, start_line + len(sliced) - 1], "content": "\n".join(sliced)[:6000]}
            lines = text.splitlines()
            sliced = lines[start_line - 1 : start_line - 1 + max_lines]
            return {"ok": True, "evidence_id": ev_id, "total_lines": len(lines), "line_range": [start_line, start_line + len(sliced) - 1], "content": "\n".join(sliced)[:6000]}

        if name == "collect_or_read_profile":
            target, shape_id = args.get("target"), args.get("shape_id")
            if target == "parent":
                cached_id = f"hist_parent_profile_{shape_id}"
                if cached_id in self.evidence_registry:
                    doc = json.loads(Path(self.evidence_registry[cached_id]["path"]).read_text(encoding="utf-8"))
                    return {"ok": True, "source": "cached_same_card_profile", "evidence_id": cached_id, "shape_id": shape_id, "kernel_timing": doc.get("kernel_timing"), "observed_launch_sequence": doc.get("observed_launch_sequence")}
                base_rep, ev_label = self._ensure_parent_evaluated(), f"profile_parent_{shape_id}"
            elif target == "candidate":
                cid = args.get("candidate_id", "")
                if cid not in self.candidates or not self.candidates[cid]["gate_passed"]:
                    self.ledger.record_anomaly("state_guard_rejections", f"Profile requested on non-gated candidate {cid}")
                    return {"ok": False, "error": f"Candidate {cid!r} has not passed correctness gate."}
                base_rep, ev_label = Path(self.candidates[cid]["eval_report"]), f"profile_cand_{cid[:8]}_{shape_id}"
            else:
                return {"ok": False, "error": "target must be 'parent' or 'candidate'"}
            rc, rep, stage_dir = self._run_gpu_stage(ev_label, "runner.profile", ["--baseline-report", str(base_rep), "--shape-id", str(shape_id), "--implementation", "candidate", "--repeats", "20"], "profile_wall_sec")
            if rc != 0 or rep is None:
                log_id = self.register_evidence(f"{ev_label}_log", stage_dir / "command.log", "command_log", f"Failed profile log {ev_label}")
                return {"ok": False, "error": f"runner.profile failed (rc={rc})", "log_evidence_id": log_id}
            ev_id = self.register_evidence(ev_label, rep, "hipprof_analysis", f"20-call hipprof analysis {ev_label}")
            gen_ids = []
            gen_dir = rep.parent / "generated"
            if gen_dir.is_dir():
                for gf in sorted(gen_dir.rglob("*")):
                    if gf.is_file() and gf.suffix in (".hip", ".cpp", ".cc", ".cu", ".py"):
                        gen_ids.append(self.register_evidence(f"{ev_label}_gen_{gf.name}", gf, "generated_kernel_source", f"Generated kernel {gf.name}"))
            doc = json.loads(rep.read_text(encoding="utf-8"))
            return {"ok": True, "evidence_id": ev_id, "generated_source_evidence_ids": gen_ids, "shape_id": shape_id, "kernel_timing": doc.get("kernel_timing"), "observed_launch_sequence": doc.get("observed_launch_sequence")}

        if name == "run_aa_calibration":
            if self.aa_calibration is not None and self.aa_calibration.get("stable"):
                return {"ok": True, "cached": True, "calibration": self.aa_calibration}
            parent_rep = self._ensure_parent_evaluated()
            rc, rep, _ = self._run_gpu_stage("aa_calibration", "runner.compare", ["--experiment", "source-bundle", "--baseline-report", str(parent_rep), "--candidate-report", str(parent_rep), *((["--shape-id", self.shapes[0]]) if len(self.shapes) == 1 else [])], "compare_wall_sec")
            if rc != 0 or rep is None:
                return {"ok": False, "error": f"A/A calibration failed (rc={rc})"}
            summary = summarize_comparison_report(json.loads(rep.read_text(encoding="utf-8")))
            shape_rows = {s: summary["shapes"][s] for s in self.shapes if s in summary["shapes"]}
            noise = max(max(r["speedup"], 1.0 / r["speedup"]) - 1.0 for r in shape_rows.values())
            spread = max(v["relative_iqr"] for r in shape_rows.values() for v in (r["reference"], r["candidate"]))
            cal = {"noise": round(noise, 6), "min_gain": round(max(0.03, 3.0 * noise), 6), "max_relative_iqr": round(spread, 6), "stable": bool(noise <= 0.10 and spread <= 0.10), "shapes": shape_rows, "report_path": str(rep), "report_sha256": digest(rep)}
            cal_path = self.out_dir / "calibration.json"
            cal_path.write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
            ev_id = self.register_evidence("aa_calibration_report", cal_path, "aa_calibration", f"A/A min_gain={cal['min_gain']} stable={cal['stable']}")
            self.aa_calibration = cal
            return {"ok": True, "evidence_id": ev_id, "calibration": {k: cal[k] for k in ("noise", "min_gain", "max_relative_iqr", "stable", "shapes")}}

        if name == "validate_and_test_patch":
            parent = CandidateStore().load(self.parent_id)
            entry = parent.manifest["entry"]
            block = int(args.get("block") if args.get("block") is not None else self.parent_plan["block"])
            threads = int(args.get("threads") if args.get("threads") is not None else self.parent_plan["threads"])
            proposal = {"hypothesis": args.get("hypothesis"), "expected_observation": args.get("expected_observation"), "falsification": args.get("falsification"), "unified_diff": args.get("unified_diff"), "edits": args.get("edits"), "plan": {"block": block, "threads": threads}}
            ok, errs, patched = validate_proposal_and_patch(parent.files, entry, proposal)
            if not ok or patched is None:
                self.ledger.record_anomaly("format_errors", "; ".join(errs))
                return {"ok": False, "category": "pre_validation_error", "errors": errs, "budget_note": "Candidate slot NOT deducted; fix errors and retry.", "candidates_remaining": self.ledger.max_new_candidates - len(self.candidates)}
            if len(self.candidates) >= self.ledger.max_new_candidates:
                self.ledger.record_anomaly("state_guard_rejections", "Candidate budget exhausted")
                return {"ok": False, "category": "budget_exhausted", "error": f"max_new_candidates={self.ledger.max_new_candidates} reached; call finalize_decision."}
            canonical_diff = patched["__canonical_diff__"]
            child = CandidateStore().apply(self.task_key, self.parent_id, canonical_diff)
            cid = child.id
            if cid in self.candidates:
                return {"ok": True, "duplicate_of_tested": True, "candidate_id": cid, "record": self.candidates[cid]}
            self.ledger.counts["candidates_registered"] += 1
            cand_idx = len(self.candidates) + 1
            cand_dir = self.out_dir / f"candidate_{cand_idx}_{cid[:8]}"
            cand_dir.mkdir(parents=True, exist_ok=True)
            (cand_dir / "change.diff").write_bytes(canonical_diff)
            (cand_dir / entry).write_bytes(child.files[entry])
            (cand_dir / "proposal.json").write_text(json.dumps({"candidate_index": cand_idx, "candidate_id": cid, "parent_id": self.parent_id, "plan": {"block": block, "threads": threads}, "hypothesis": proposal["hypothesis"], "expected_observation": proposal["expected_observation"], "falsification": proposal["falsification"], "patch_sha256": hashlib.sha256(canonical_diff).hexdigest()}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            self._ensure_parent_evaluated()
            rc, rep, stage_dir = self._run_gpu_stage(f"eval_cand_{cand_idx}_{cid[:8]}", "runner.evaluate", ["--task", self.task_key, "--candidate-id", cid, "--scope", "all", "--block", str(block), "--threads", str(threads)], "evaluate_wall_sec")
            log_ev = self.register_evidence(f"cand_{cand_idx}_eval_log", stage_dir / "command.log", "command_log", f"Evaluation log for {cid[:12]}")
            if rc != 0 or rep is None:
                diag = extract_eval_failure_details(rep)
                rep_ev = self.register_evidence(f"cand_{cand_idx}_eval_report", rep, "evaluation_report", f"Failed evaluation report for {cid[:12]}") if (rep and rep.is_file()) else None
                wlog_ev = self.register_evidence(f"cand_{cand_idx}_worker_log", Path(diag["worker_log_path"]), "worker_log", f"Worker compiler/runtime log for {cid[:12]}") if (diag["worker_log_path"] and Path(diag["worker_log_path"]).is_file()) else None
                self.ledger.record_anomaly("compile_or_numeric_fails", f"Candidate {cid[:12]} {diag['status']} at {diag['stage']}: {diag['error'][:160]}")
                self.candidates[cid] = {"candidate_index": cand_idx, "candidate_id": cid, "plan": {"block": block, "threads": threads}, "gate_passed": False, "status": diag["status"], "error": diag["error"], "eval_report": str(rep) if rep else None, "log_evidence_id": wlog_ev or log_ev, "paired_result": None}
                return {"ok": False, "category": "compile_or_runtime_fail", "candidate_id": cid, "status": diag["status"], "stage": diag["stage"], "error": diag["error"], "worker_log_tail": diag["worker_log_tail"], "eval_evidence_id": rep_ev, "worker_log_evidence_id": wlog_ev, "log_evidence_id": log_ev, "candidates_remaining": self.ledger.max_new_candidates - len(self.candidates)}
            ev_doc = json.loads(rep.read_text(encoding="utf-8"))
            rep_ev = self.register_evidence(f"cand_{cand_idx}_eval_report", rep, "evaluation_report", f"Evaluation report for {cid[:12]}")
            corr = ev_doc.get("correctness") or {}
            gate_passed = bool(ev_doc.get("status") in ("pass", "provisional_pass") and corr.get("status") in ("pass", "provisional_pass"))
            cases = corr.get("cases") or []
            max_abs = max((float(c.get("max_abs_error", 0.0) or 0.0) for c in cases if isinstance(c, dict)), default=0.0)
            if not gate_passed:
                self.ledger.record_anomaly("compile_or_numeric_fails", f"Candidate {cid[:12]} failed gate status={ev_doc.get('status')}")
            self.candidates[cid] = {"candidate_index": cand_idx, "candidate_id": cid, "plan": {"block": block, "threads": threads}, "hypothesis": proposal["hypothesis"], "expected_observation": proposal["expected_observation"], "falsification": proposal["falsification"], "gate_passed": gate_passed, "status": ev_doc.get("status"), "cases_count": len(cases), "max_abs_error": max_abs, "eval_report": str(rep), "eval_evidence_id": rep_ev, "log_evidence_id": log_ev, "paired_result": None}
            return {"ok": gate_passed, "candidate_id": cid, "candidate_index": cand_idx, "gate_passed": gate_passed, "status": ev_doc.get("status"), "cases_checked": len(cases), "max_abs_error": max_abs, "eval_evidence_id": rep_ev, "log_evidence_id": log_ev, "candidates_remaining": self.ledger.max_new_candidates - len(self.candidates)}

        if name == "run_paired_confirmation":
            cid = args.get("candidate_id", "")
            if cid not in self.candidates or not self.candidates[cid]["gate_passed"]:
                self.ledger.record_anomaly("state_guard_rejections", f"Paired benchmark blocked: candidate {cid[:12]} not gate-passed")
                return {"ok": False, "error": f"State guard blocked paired benchmark: candidate {cid!r} has not been evaluated or did not pass correctness gate."}
            if self.aa_calibration is None:
                cal_res = self._handle_tool("run_aa_calibration", {})
                if not cal_res.get("ok"):
                    return {"ok": False, "error": "Automatic A/A calibration failed."}
            if not self.aa_calibration.get("stable"):
                return {"ok": False, "error": f"A/A calibration unstable: {self.aa_calibration}"}
            min_gain = float(self.aa_calibration["min_gain"])
            parent_rep, cand_rep = self._ensure_parent_evaluated(), Path(self.candidates[cid]["eval_report"])
            cand_idx = self.candidates[cid]["candidate_index"]
            windows_by_shape: dict[str, list[dict]] = {s: [] for s in self.shapes}
            window_evidence_ids = []
            for win_label in ("screen", "confirm-1", "confirm-2"):
                rc, rep, _ = self._run_gpu_stage(f"pair_c{cand_idx}_{win_label}", "runner.compare", ["--experiment", "source-bundle", "--baseline-report", str(parent_rep), "--candidate-report", str(cand_rep), *((["--shape-id", self.shapes[0]]) if len(self.shapes) == 1 else [])], "compare_wall_sec")
                if rc != 0 or rep is None:
                    return {"ok": False, "error": f"Paired window {win_label} failed (rc={rc})"}
                window_evidence_ids.append(self.register_evidence(f"cand_{cand_idx}_{win_label}_report", rep, "paired_comparison", f"Paired {win_label} for {cid[:12]}"))
                doc = json.loads(rep.read_text(encoding="utf-8"))
                summary = summarize_comparison_report(doc)
                for s in self.shapes:
                    row = summary["shapes"][s]
                    ref_m, cnd_m, spd = row["reference"], row["candidate"], float(row["speedup"])
                    iqr = max(float(ref_m["relative_iqr"]), float(cnd_m["relative_iqr"]))
                    windows_by_shape[s].append({"window": win_label, "run_id": doc.get("run_id"), "parent_us": round(float(ref_m["median_us"]), 4), "candidate_us": round(float(cnd_m["median_us"]), 4), "parent_p90_us": round(float(ref_m.get("p90_us", ref_m["median_us"])), 4), "candidate_p90_us": round(float(cnd_m.get("p90_us", cnd_m["median_us"])), 4), "speedup": round(spd, 6), "max_relative_iqr": round(iqr, 6), "class": _classify_window(spd, min_gain, iqr, 0.10)})
            shape_verdicts = {s: ("unstable" if ("unstable" in {w["class"] for w in wl} or len({w["class"] for w in wl}) != 1) else wl[0]["class"]) for s, wl in windows_by_shape.items()}
            eligible = all(v in ("gain", "tie") for v in shape_verdicts.values()) and any(v == "gain" for v in shape_verdicts.values())
            paired_payload = {"candidate_id": cid, "min_gain_threshold": min_gain, "shape_verdicts": shape_verdicts, "eligible_for_archive": eligible, "windows_by_shape": windows_by_shape, "window_evidence_ids": window_evidence_ids}
            cand_dir = self.out_dir / f"candidate_{cand_idx}_{cid[:8]}"
            (cand_dir / "paired_result.json").write_text(json.dumps(paired_payload, indent=2) + "\n", encoding="utf-8")
            with (cand_dir / "paired_summary.csv").open("w", newline="", encoding="utf-8") as csv_fp:
                writer = csv.DictWriter(csv_fp, fieldnames=["shape_id", "window", "run_id", "parent_us", "candidate_us", "parent_p90_us", "candidate_p90_us", "speedup", "max_relative_iqr", "class", "shape_verdict"])
                writer.writeheader()
                for s in self.shapes:
                    for w in windows_by_shape[s]:
                        writer.writerow({"shape_id": s, **w, "shape_verdict": shape_verdicts[s]})
            self.candidates[cid]["paired_result"] = paired_payload
            return {"ok": True, **paired_payload}

        if name == "finalize_decision":
            action, stop_reason, selected_cid = args.get("action"), str(args.get("stop_reason") or "").strip(), args.get("selected_candidate_id")
            if action not in ("archive_candidate", "retain_parent"):
                return {"ok": False, "error": "action must be 'archive_candidate' or 'retain_parent'"}
            if len(stop_reason) < 12:
                return {"ok": False, "error": "stop_reason must be >= 12 chars"}
            if action == "archive_candidate":
                if not selected_cid or selected_cid not in self.candidates:
                    self.ledger.record_anomaly("state_guard_rejections", "archive_candidate with unevaluated candidate")
                    return {"ok": False, "error": f"Candidate {selected_cid!r} was not evaluated in this session."}
                crec = self.candidates[selected_cid]
                paired = crec.get("paired_result")
                if not crec.get("gate_passed") or not paired:
                    self.ledger.record_anomaly("state_guard_rejections", "archive_candidate without 3-window confirmation")
                    return {"ok": False, "error": f"Candidate {selected_cid!r} has not completed 3-window confirmation."}
                if not paired.get("eligible_for_archive"):
                    self.ledger.record_anomaly("state_guard_rejections", f"Candidate {selected_cid[:12]} ineligible: {paired['shape_verdicts']}")
                    return {"ok": False, "error": f"Candidate {selected_cid[:12]} verdicts {paired['shape_verdicts']} do not meet archive rule. Use retain_parent."}
            elif not self.unit_test_mode and len(self.candidates) == 0:
                self.ledger.record_anomaly("state_guard_rejections", "retain_parent before testing any candidate")
                return {"ok": False, "error": "Test at least 1 new candidate before calling retain_parent."}
            decision = {"action": action, "retained_id": selected_cid if action == "archive_candidate" else self.parent_id, "parent_id": self.parent_id, "selected_candidate_id": selected_cid if action == "archive_candidate" else None, "stop_reason": stop_reason, "candidates_tested": len(self.candidates), "candidate_summaries": {k: {"candidate_index": v["candidate_index"], "plan": v["plan"], "gate_passed": v["gate_passed"], "shape_verdicts": (v["paired_result"] or {}).get("shape_verdicts")} for k, v in self.candidates.items()}}
            self.final_decision, self.finished = decision, True
            (self.out_dir / "decision.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            return {"ok": True, "finalized": True, "decision": decision}

        return {"ok": False, "error": f"Unknown tool: {name!r}"}
