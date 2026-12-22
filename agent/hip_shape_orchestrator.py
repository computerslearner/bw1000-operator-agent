"""Deterministic mode orchestration for the shape-aware single HIP Agent."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from agent.hip_shape_feedback import ShapeAgentRequest, ShapeAwareFeedbackController


MODE_ORDER = ("diagnosis", "plan", "code", "repair", "decision")


def _digest(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass
class ShapeAgentOrchestrator:
    """Keep short mode receipts while preventing invalid mode transitions."""

    controller: ShapeAwareFeedbackController
    request: ShapeAgentRequest
    receipts: list[dict[str, Any]] = field(default_factory=list)

    def _record(self, mode: str, payload: Mapping[str, Any], usage: Mapping[str, Any]) -> dict[str, Any]:
        receipt = {
            "mode": mode,
            "shape_id": self.request.shape.shape_id,
            "route_skill": self.request.route.selected_skill,
            "payload_sha256": _digest(payload),
            "usage": dict(usage),
        }
        self.receipts.append(receipt)
        return receipt

    def request_mode(
        self,
        *,
        mode: str,
        model_config: Mapping[str, Any],
        schema: Mapping[str, Any] | None = None,
        system_prompt: str | None = None,
        timeout_seconds: float = 180.0,
        backend: Any | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if mode not in MODE_ORDER:
            raise ValueError(f"unknown Agent mode: {mode}")
        if mode != self.request.mode:
            raise ValueError(f"request was bound for mode {self.request.mode!r}, got {mode!r}")
        payload, usage = self.controller.invoke_model(
            self.request,
            model_config=model_config,
            system_prompt=system_prompt,
            schema=schema,
            timeout_seconds=timeout_seconds,
            backend=backend,
        )
        validated = self.controller.validate_mode_response(self.request, payload)
        self._record(mode, validated, usage)
        return validated, usage

    def apply_code_response(self, response: Mapping[str, Any]):
        if self.request.mode not in {"code", "repair"}:
            raise ValueError("only code or repair requests can publish a HIP candidate")
        self.controller.validate_mode_response(self.request, response)
        attempt = self.controller.apply_feedback_response(
            self.request,
            parent_id=str(self.request.context["candidate_gate"]["parent_candidate_id"]),
            response=response,
        )
        self._record(self.request.mode, {"candidate_id": attempt.candidate_id, "response": dict(response)}, {})
        return attempt

    def receipt_bundle(self) -> dict[str, Any]:
        return {
            "schema_version": "hip-shape-agent-receipts-v1",
            "shape_id": self.request.shape.shape_id,
            "context_sha256": self.request.context_sha256,
            "route": self.request.route.to_dict(),
            "receipts": list(self.receipts),
        }

