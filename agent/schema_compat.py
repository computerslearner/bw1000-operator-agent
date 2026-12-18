"""Compatibility checks and minimal transforms for vLLM/xgrammar JSON schemas."""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any


class SchemaCompatibilityError(ValueError):
    def __init__(self, path: str, reason: str):
        super().__init__(f"{path}: {reason}")
        self.path = path
        self.reason = reason


def schema_hash(schema: dict[str, Any]) -> str:
    raw = json.dumps(schema, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _array_item_type(path: str, node: dict[str, Any]) -> dict[str, Any]:
    if isinstance(node.get("const"), list) and node["const"]:
        value = node["const"][0]
        if isinstance(value, str):
            return {"type": "string"}
        if isinstance(value, (int, float)):
            return {"type": "number"}
    if any(token in path for token in ("shape_ids", "hardware_evidence_ids", "proof_obligations", "tested_config_ids", "allowed_mechanisms", "forbidden_mechanisms")):
        return {"type": "string"}
    if path.endswith("edits"):
        return {"type": "object"}
    return {"type": "number"}


def validate_schema_compat(schema: dict[str, Any]) -> None:
    """Reject array forms that trigger xgrammar's prefixItems/minItems error."""
    def visit(node: Any, path: str) -> None:
        if isinstance(node, dict):
            if node.get("type") == "array":
                prefix = node.get("prefixItems")
                minimum = node.get("minItems")
                maximum = node.get("maxItems")
                if prefix is not None and not isinstance(prefix, list):
                    raise SchemaCompatibilityError(path, "prefixItems must be an array")
                if "items" not in node and prefix is None:
                    raise SchemaCompatibilityError(path, "array requires items or prefixItems")
                if prefix is not None and isinstance(minimum, int) and minimum > len(prefix) and node.get("items") in (None, False):
                    raise SchemaCompatibilityError(path + ".minItems", "minItems exceeds prefixItems length")
                if prefix is not None and isinstance(maximum, int) and maximum > len(prefix) and node.get("items") is False:
                    raise SchemaCompatibilityError(path + ".maxItems", "maxItems exceeds prefixItems length")
                if "prefixItems" in node and "items" in node and node["items"] is not False and not isinstance(node["items"], dict):
                    raise SchemaCompatibilityError(path + ".items", "items must be an object with prefixItems")
            for key, value in node.items():
                if key in {"properties", "$defs", "definitions"} and isinstance(value, dict):
                    for name, child in value.items():
                        visit(child, f"{path}.{key}.{name}")
                elif key in {"items", "prefixItems", "additionalProperties", "allOf", "anyOf", "oneOf", "not", "if", "then", "else"}:
                    if isinstance(value, list):
                        for index, child in enumerate(value):
                            visit(child, f"{path}.{key}[{index}]")
                    else:
                        visit(value, f"{path}.{key}")

    visit(schema, "$")


def compatibilize_schema(schema: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply only the minimal array-item repair, returning before/after hashes."""
    transformed = copy.deepcopy(schema)
    changes: list[dict[str, Any]] = []

    def visit(node: Any, path: str) -> None:
        if not isinstance(node, dict):
            return
        if node.get("type") == "array" and "items" not in node and "prefixItems" not in node:
            node["items"] = _array_item_type(path, node)
            changes.append({"path": path, "change": "added_items_schema"})
        for key, value in list(node.items()):
            if key in {"properties", "$defs", "definitions"} and isinstance(value, dict):
                for name, child in value.items():
                    visit(child, f"{path}.{key}.{name}")
            elif key in {"items", "prefixItems", "additionalProperties", "allOf", "anyOf", "oneOf", "not", "if", "then", "else"}:
                if isinstance(value, list):
                    for index, child in enumerate(value):
                        visit(child, f"{path}.{key}[{index}]")
                else:
                    visit(value, f"{path}.{key}")

    before = schema_hash(schema)
    visit(transformed, "$")
    validate_schema_compat(transformed)
    after = schema_hash(transformed)
    return transformed, {"before_sha256": before, "after_sha256": after, "changes": changes}


def validate_proposal_contract(schema: dict[str, Any]) -> None:
    """Ensure schema repair never removes semantic/schedule/evidence edit guards."""
    required = set(schema.get("required", []))
    needed = {"action", "mechanism", "route", "shape_ids", "hardware_evidence_ids",
              "resource_prediction", "edits", "expected_schedule_delta", "proof_obligations"}
    missing = needed - required
    if missing:
        raise SchemaCompatibilityError("$.required", "missing Proposal v2 fields: " + ",".join(sorted(missing)))
    edit = schema.get("properties", {}).get("edits", {}).get("items", {})
    edit_required = set(edit.get("required", []))
    for field in ("file", "unique_anchor", "old_hash", "new_text", "expected_match_count"):
        if field not in edit_required:
            raise SchemaCompatibilityError("$.properties.edits.items.required", f"missing {field}")


__all__ = ["SchemaCompatibilityError", "schema_hash", "validate_schema_compat",
           "compatibilize_schema", "validate_proposal_contract"]
