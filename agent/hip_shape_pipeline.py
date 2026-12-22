"""Gate-ordered execution contract for one shape-scoped HIP candidate."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol

from optimization.hip_campaign import FeedbackAttempt, TimingGate


class ShapeCandidateBackend(Protocol):
    def compile_candidate(self, candidate_id: str, work_dir: Path) -> Mapping[str, Any]: ...
    def check_correctness(self, candidate_id: str, work_dir: Path) -> Mapping[str, Any]: ...
    def compare_same_card(self, parent_id: str, candidate_id: str, shape_id: str, work_dir: Path) -> TimingGate: ...


@dataclass
class ShapeCandidatePipeline:
    """Compile, verify, then time one candidate.  No failed stage is timed."""

    backend: ShapeCandidateBackend
    work_dir: Path
    receipts: list[dict[str, Any]] = field(default_factory=list)

    def _receipt(self, stage: str, payload: Mapping[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self.receipts.append({
            "stage": stage,
            "payload_sha256": hashlib.sha256(raw).hexdigest(),
            "summary": dict(payload),
        })

    def run(self, *, attempt: FeedbackAttempt, shape_id: str) -> dict[str, Any]:
        if not attempt.candidate_id:
            result = {"decision": "retain_g0", "status": "no_candidate", "shape_id": shape_id}
            self._receipt("skip", result)
            return result
        self.work_dir.mkdir(parents=True, exist_ok=True)
        candidate_id = attempt.candidate_id
        compile_report = dict(self.backend.compile_candidate(candidate_id, self.work_dir / "compile"))
        self._receipt("compile", compile_report)
        if compile_report.get("status") not in {"passed", "provisional_pass"}:
            return {"decision": "retain_g0", "status": "compile_failed", "candidate_id": candidate_id, "compile": compile_report}
        if compile_report.get("structural_changed") is False:
            return {"decision": "retain_g0", "status": "unchanged_device_graph", "candidate_id": candidate_id, "compile": compile_report}
        correctness = dict(self.backend.check_correctness(candidate_id, self.work_dir / "correctness"))
        self._receipt("correctness", correctness)
        if correctness.get("status") not in {"passed", "provisional_pass"}:
            return {"decision": "retain_g0", "status": "correctness_failed", "candidate_id": candidate_id, "compile": compile_report, "correctness": correctness}
        timing = self.backend.compare_same_card(attempt.parent_id, candidate_id, shape_id, self.work_dir / "timing")
        if not isinstance(timing, TimingGate):
            raise TypeError("compare_same_card must return TimingGate")
        timing_dict = timing.to_dict()
        self._receipt("timing", timing_dict)
        decision = "promote" if timing.passed else "retain_g0"
        return {
            "decision": decision,
            "status": "promoted" if timing.passed else "timing_rejected",
            "candidate_id": candidate_id,
            "compile": compile_report,
            "correctness": correctness,
            "timing": timing_dict,
        }

    def receipt_bundle(self) -> dict[str, Any]:
        return {"schema_version": "hip-shape-candidate-pipeline-v1", "receipts": list(self.receipts)}

