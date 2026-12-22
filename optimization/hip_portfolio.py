"""Fail-closed shape-to-HIP candidate portfolios.

Generated HIP from the frozen TileLang path is shape-specialized.  A feedback
candidate therefore belongs to exactly one generated shape.  This module keeps
the L04 experiment and the L03/M04 frozen fallbacks in one auditable routing
manifest without copying kernel sources or changing the runner contract.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from optimization.hip_candidates import HIPCandidateStore, HIPSourceCandidate


SCHEMA_VERSION = "hip-shape-portfolio-v1"


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


@dataclass(frozen=True)
class ShapeBinding:
    shape_id: str
    candidate_id: str
    source_sha256: str
    role: str
    fallback_shapes: tuple[str, ...] = ()
    launch: Mapping[str, Any] | None = None
    device_package_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape_id": self.shape_id,
            "candidate_id": self.candidate_id,
            "source_sha256": self.source_sha256,
            "role": self.role,
            "fallback_shapes": list(self.fallback_shapes),
            "launch": dict(self.launch) if isinstance(self.launch, Mapping) else None,
            "device_package_sha256": self.device_package_sha256,
        }


@dataclass(frozen=True)
class HIPShapePortfolio:
    task_key: str
    task_hash: str
    hardware_snapshot_sha256: str
    bindings: Mapping[str, ShapeBinding]
    portfolio_id: str
    formal_performance_eligible: bool = False

    @classmethod
    def create(
        cls,
        *,
        store: HIPCandidateStore,
        task_key: str,
        task_hash: str,
        hardware_snapshot_sha256: str,
        bindings: Mapping[str, Mapping[str, Any]],
        required_shapes: Sequence[str],
        formal_performance_eligible: bool = False,
    ) -> "HIPShapePortfolio":
        if not isinstance(task_key, str) or not task_key or not isinstance(task_hash, str) or len(task_hash) != 64:
            raise ValueError("portfolio task identity is invalid")
        if not isinstance(hardware_snapshot_sha256, str) or len(hardware_snapshot_sha256) != 64:
            raise ValueError("portfolio hardware snapshot digest is required")
        required = [str(item) for item in required_shapes]
        if not required or len(set(required)) != len(required):
            raise ValueError("required_shapes must contain unique shape IDs")
        if set(bindings) != set(required):
            raise ValueError("portfolio bindings must cover exactly the required shapes")

        normalized: dict[str, ShapeBinding] = {}
        seen_candidates: set[str] = set()
        for shape_id in required:
            raw = bindings[shape_id]
            if not isinstance(raw, Mapping):
                raise ValueError(f"binding for {shape_id} must be an object")
            candidate_id = raw.get("candidate_id")
            if not isinstance(candidate_id, str) or len(candidate_id) != 64:
                raise ValueError(f"binding for {shape_id} lacks candidate_id")
            candidate = store.load(candidate_id, task_key=task_key, task_hash=task_hash)
            declared_shape = candidate.shape_id
            role = str(raw.get("role", "candidate"))
            if role not in ("candidate", "fallback", "control"):
                raise ValueError(f"invalid portfolio role for {shape_id}: {role}")
            # Historical G0 bundles are accepted only as explicit frozen
            # fallbacks. New feedback candidates must carry shape_scope.
            if declared_shape != shape_id and not (
                declared_shape is None and role in ("fallback", "control") and raw.get("legacy_frozen") is True
            ):
                raise ValueError(
                    f"candidate {candidate_id} is bound to shape {declared_shape!r}, expected {shape_id!r}"
                )
            if candidate_id in seen_candidates:
                raise ValueError("one HIP candidate cannot serve multiple shape IDs")
            seen_candidates.add(candidate_id)
            source_sha256 = raw.get("source_sha256", candidate.source_sha256)
            if source_sha256 != candidate.source_sha256:
                raise ValueError(f"source hash mismatch for portfolio shape {shape_id}")
            fallback_shapes = tuple(str(item) for item in raw.get("fallback_shapes", ()))
            if any(item not in required for item in fallback_shapes):
                raise ValueError(f"fallback_shapes for {shape_id} references an unregistered shape")
            normalized[shape_id] = ShapeBinding(
                shape_id=shape_id,
                candidate_id=candidate_id,
                source_sha256=source_sha256,
                role=role,
                fallback_shapes=fallback_shapes,
                launch=dict(raw["launch"]) if isinstance(raw.get("launch"), Mapping) else None,
                device_package_sha256=(str(raw["device_package_sha256"])
                                       if raw.get("device_package_sha256") is not None else None),
            )
        body = {
            "schema_version": SCHEMA_VERSION,
            "task_key": task_key,
            "task_hash": task_hash,
            "hardware_snapshot_sha256": hardware_snapshot_sha256,
            "bindings": {key: value.to_dict() for key, value in sorted(normalized.items())},
            "formal_performance_eligible": bool(formal_performance_eligible),
        }
        return cls(task_key, task_hash, hardware_snapshot_sha256, normalized, _digest(body), bool(formal_performance_eligible))

    def to_dict(self) -> dict[str, Any]:
        body = {
            "schema_version": SCHEMA_VERSION,
            "task_key": self.task_key,
            "task_hash": self.task_hash,
            "hardware_snapshot_sha256": self.hardware_snapshot_sha256,
            "bindings": {key: value.to_dict() for key, value in sorted(self.bindings.items())},
            "formal_performance_eligible": self.formal_performance_eligible,
        }
        body["portfolio_id"] = self.portfolio_id
        return body

    def route(self, shape_id: str, store: HIPCandidateStore) -> HIPSourceCandidate:
        if shape_id not in self.bindings:
            raise KeyError(f"shape {shape_id!r} is not registered in portfolio")
        binding = self.bindings[shape_id]
        candidate = store.load(binding.candidate_id, task_key=self.task_key, task_hash=self.task_hash)
        if candidate.source_sha256 != binding.source_sha256:
            raise ValueError(f"portfolio source hash changed for shape {shape_id}")
        if candidate.shape_id not in (shape_id, None):
            raise ValueError(f"portfolio route shape mismatch for {shape_id}")
        return candidate

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return target


def load_portfolio(path: Path | str, *, store: HIPCandidateStore) -> HIPShapePortfolio:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported HIP shape portfolio schema")
    bindings = data.get("bindings")
    if not isinstance(bindings, Mapping):
        raise ValueError("portfolio bindings must be an object")
    portfolio = HIPShapePortfolio.create(
        store=store,
        task_key=str(data["task_key"]),
        task_hash=str(data["task_hash"]),
        hardware_snapshot_sha256=str(data["hardware_snapshot_sha256"]),
        bindings=bindings,
        required_shapes=list(bindings),
        formal_performance_eligible=bool(data.get("formal_performance_eligible", False)),
    )
    if data.get("portfolio_id") != portfolio.portfolio_id:
        raise ValueError("portfolio identity mismatch")
    return portfolio
