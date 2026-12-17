"""Proposal v2 prompt and adapter for Feedback preflight runs.

This adapter keeps model context compact and structured.  It converts a valid
Proposal v2 into the existing bounded edit API only after semantic admission;
the legacy scheduler is never allowed to reject a schedule merely because its
AST shape changed.
"""
from __future__ import annotations

import copy
from typing import Any

from . import controller_v2


SYSTEM = """你是 BW1000/gfx936 的硬件感知 Feedback 优化器。仅输出 Proposal v2 JSON，字段必须完整且不得附加字段。
execution_schedule/execution plan 可以变化，但 semantic_contract 必须逐项保持不变。禁止把“schedule changed computation structure”当作语义失败；先比较 semantic_contract。
只能选择登记的 mechanism 和 route。先说明可证伪假设、wave64/CU/LDS/register 资源预测与反证；source=prediction 的资源范围不能冒充实测。编辑必须是唯一锚点、old_hash 和一次匹配。禁止 import_source、未知 API、融合边界、输入输出签名、dtype、布局、归约轴、数学公式和输出写回契约改变。
第一轮必须引用父版、operator-skill、BW1000 快照、目标 shape、父版 execution_schedule、已覆盖 mechanism 和已测瓶颈。后续轮次必须引用上轮失败类别、编译行、数值误差、完整调用耗时、IQR、设备图差异和已尝试 mechanism。repair 只修当前失败，不放宽 semantic_contract；没有合法新机制就 action=noop。"""


def prompt_context(*, task: str, shape: str, dims: list[int], arm: str,
                   semantic: dict[str, Any], schedule: dict[str, Any],
                   hardware: dict[str, Any], operator_skill: str,
                   history: list[dict[str, Any]], mechanisms_seen: list[str],
                   bottleneck: dict[str, Any] | None = None,
                   editable_anchors: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Build a request packet without copying editable source into the prompt."""
    compact_history = []
    for row in history[-2:]:
        compact_history.append({k: row[k] for k in (
            "round", "route", "failure_class", "compile_line", "numeric_error",
            "full_call_us", "iqr", "device_graph_diff", "mechanism") if k in row})
    return {
        "task": task, "shape": shape, "dims": list(dims), "arm": arm,
        "parent_semantic_contract": copy.deepcopy(semantic),
        "parent_execution_schedule": copy.deepcopy(schedule),
        "hardware_snapshot": copy.deepcopy(hardware),
        # The model receives short anchor IDs and hashes, not a duplicated
        # kernel body.  The controller resolves the selected anchor locally.
        "editable_anchors": copy.deepcopy(editable_anchors or []),
        "operator_skill": operator_skill,
        "mechanisms_seen": sorted(set(mechanisms_seen)),
        "bottleneck": copy.deepcopy(bottleneck or {}),
        "history": compact_history,
        "contract_instruction": "execution_schedule may change; semantic_contract must remain identical",
    }


def request_schema() -> dict[str, Any]:
    return controller_v2.schema()


def apply_feedback_proposal(raw: str, task: str, dims: list[int], state: dict[str, Any],
                            proposal: dict[str, Any], *, shape_ids: set[str],
                            hardware_evidence_ids: set[str],
                            parent_semantic: dict[str, Any],
                            candidate_semantic: dict[str, Any],
                            parent_schedule: dict[str, Any],
                            candidate_schedule: dict[str, Any]) -> dict[str, Any] | None:
    admitted = controller_v2.validate_proposal(
        proposal, task=task, shape_ids=shape_ids,
        hardware_evidence_ids=hardware_evidence_ids,
        parent_semantic=parent_semantic, candidate_semantic=candidate_semantic,
        parent_schedule=parent_schedule, candidate_schedule=candidate_schedule)
    if proposal["action"] == "noop":
        return None
    # Keep schema/replay imports usable on the Windows host where the device
    # runner's POSIX-only dependencies are intentionally unavailable.
    from . import cooperative_edit
    edits = [{"old": e["unique_anchor"], "new": e["new_text"]}
             for e in proposal["edits"]]
    if any(e["file"] != "editable_kernel_body" for e in proposal["edits"]):
        # Host/build edits are admitted only when the proposal carries an
        # explicit target-shape guard.  This preserves the original build for
        # every other registered geometry.
        dims = parent_semantic.get("shape_spec", {}).get("dims", [])
        updated = controller_v2.apply_exact_edits(raw, proposal["edits"])
        if not controller_v2.has_shape_guard(updated, dims):
            raise ValueError("target shape guard missing from host schedule edit")
        return {"source": updated, "body": state.get("body", ""),
                "mode": state.get("mode", "original"),
                "ast": controller_v2.fingerprint(updated),
                "action": proposal["action"], "controller_transforms": ["target_shape_guard"],
                "proposal_v2": admitted, "route": proposal["route"],
                "mechanism": proposal["mechanism"]}
    # local edits preserve the original host closure and are then rendered with
    # the existing shape guard.  Semantic admission above permits AST changes
    # when they are execution-plan changes.
    legacy = {"action": "local", "edits": edits, "body": "",
              "hypothesis": "Proposal v2 admitted"}
    if task == "matmul_v1" and "T.import_source" in state.get("body", ""):
        # The parent G0 owns a verified compiler bridge.  Preserve its exact
        # AST while applying a body-local schedule edit, then use the existing
        # shape-specific variant wrapper.  The model cannot add or rewrite the
        # bridge because Proposal v2 rejects import_source in new_text.
        body = cooperative_edit.replacements(state["body"], edits)
        if body.count("T.import_source") != state["body"].count("T.import_source"):
            raise ValueError("fixed import_source bridge changed")
        source = cooperative_edit.variant(raw, dims, body)
        result = {"source": source, "body": body, "mode": state.get("mode", "original"),
                  "ast": cooperative_edit.identity(body), "action": proposal["action"],
                  "controller_transforms": ["preserve_fixed_import_source"]}
    else:
        result = cooperative_edit.edit(raw, task, dims, state, legacy)
    if not controller_v2.has_shape_guard(result["source"], dims):
        raise ValueError("target shape guard missing from schedule candidate")
    result["proposal_v2"] = admitted
    result["route"] = proposal["route"]
    result["mechanism"] = proposal["mechanism"]
    return result


__all__ = ["SYSTEM", "prompt_context", "request_schema", "apply_feedback_proposal"]
