"""Conservative normalization for HIP feedback-Agent unified patches.

Model responses are evidence.  The raw response is never replaced.  This
module only repairs transport-level damage that does not change the patch
body, currently escaped newlines, Markdown fences, and stale unified-diff
hunk counts.  Semantic edits remain the responsibility of ``apply_diff`` and
the HIP transform validator.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass


_HUNK = re.compile(r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? \+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@(?P<context>.*)$")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _decode_transport(raw: str) -> tuple[str, list[str]]:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    reasons: list[str] = []
    # Some API wrappers return a JSON string containing literal backslash-n
    # sequences.  Decode only when no real line break exists, so source text
    # containing an intentional escape is left untouched.
    if "\n" not in text and "\\n" in text:
        text = text.replace("\\r", "\r").replace("\\n", "\n")
        reasons.append("escaped_newlines_decoded")
    lines = text.splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines.pop()
        reasons.append("markdown_fence_removed")
        text = "\n".join(lines)
    if text and not text.endswith("\n"):
        text += "\n"
    return text, reasons


def _normalize_hunks(text: str) -> tuple[str, list[str]]:
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    reasons: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        match = _HUNK.match(line.rstrip("\n"))
        if not match:
            out.append(line)
            i += 1
            continue
        body: list[str] = []
        i += 1
        while i < len(lines) and not lines[i].startswith("@@ "):
            # A new file header starts a new file section, although the scope
            # validator will reject multi-file patches later.
            if lines[i].startswith(("--- ", "+++ ")) and body:
                break
            body.append(lines[i])
            i += 1
        old_count = sum(1 for item in body if item.startswith((" ", "-")))
        new_count = sum(1 for item in body if item.startswith((" ", "+")))
        old_declared = int(match.group("old_count") or "1")
        new_declared = int(match.group("new_count") or "1")
        if (old_declared, new_declared) != (old_count, new_count):
            reasons.append("unified_hunk_counts_recomputed")
        old_count_text = f",{old_count}" if old_count != 1 else ""
        new_count_text = f",{new_count}" if new_count != 1 else ""
        out.append(
            f"@@ -{match.group('old_start')}{old_count_text} +{match.group('new_start')}{new_count_text} @@"
            f"{match.group('context')}\n"
        )
        out.extend(body)
    return "".join(out), reasons


@dataclass(frozen=True)
class NormalizedPatch:
    raw_sha256: str
    normalized_sha256: str
    patch: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "raw_patch_sha256": self.raw_sha256,
            "normalized_patch_sha256": self.normalized_sha256,
            "normalization_reason": list(self.reasons),
        }


def normalize_feedback_patch(raw: str | bytes) -> NormalizedPatch:
    """Normalize transport damage while retaining hashes and reasons.

    No patch is accepted as a valid HIP edit here.  Callers must still run
    ``validate_patch_scope`` and ``apply_diff`` after normalization.
    """
    if isinstance(raw, bytes):
        raw_text = raw.decode("utf-8")
    elif isinstance(raw, str):
        raw_text = raw
    else:
        raise TypeError("raw feedback patch must be UTF-8 bytes or text")
    text, reasons = _decode_transport(raw_text)
    text, hunk_reasons = _normalize_hunks(text)
    reasons.extend(hunk_reasons)
    return NormalizedPatch(_sha256(raw_text), _sha256(text), text, tuple(dict.fromkeys(reasons)))
