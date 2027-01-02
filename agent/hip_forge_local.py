"""A narrow edit of a live generated kernel. No annotations are written into the parent."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import re

from agent.hip_forge_generation import _fragment, check_body_precision
from agent.hip_forge_runtime import require
from optimization.hip_gfx936_library import _strip_cpp_comments_and_strings, apply_slot_patch

PREFIX = "LOOP_BODY_"
_LEXEME = re.compile(
    r"""//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|"""
    r"\w+|<<=|>>=|->\*|\+\+|--|&&|\|\||::|->|<<|>>|[+\-*/%&|^<>!=]=|##|\S")


def same_code(before, after):
    def tokens(code):
        return [s for s in _LEXEME.findall(code) if not s.startswith(("//","/*"))]
    return tokens(before) == tokens(after)


def edit_anchors(body):
    """Reference executable lines in the current span. The Judge names one change site."""
    clean = _strip_cpp_comments_and_strings(body)
    candidates = [(i, line.strip()) for i, line in enumerate(clean.splitlines(), 1)
                  if not line.lstrip().startswith("#") and re.search(r"\w", line)
                  and re.search(r"[=;(]", line)]
    # Bound the grammar even for long unrolled bodies. Prefer address and arithmetic sites.
    candidates.sort(key=lambda item: ("[" not in item[1] and "return" not in item[1],
                                      "=" not in item[1]))
    return {str(i): line[:180] for i, line in candidates[:3]}


def edit_context(source, body):
    """Small read-only slice around a unique editable span, plus referenced definitions."""
    if not body or source.count(body) != 1 or len(source) <= 1800:
        return source
    left, _, right = source.partition(body)
    before, after = left.splitlines(), right.splitlines()
    names = set(re.findall(r"\b[A-Za-z_]\w*\b", _strip_cpp_comments_and_strings(body)))
    names.difference_update("int float const auto unsigned for if return else static_cast reinterpret_cast".split())
    relevant = []
    for line in reversed(before[:-6]):
        tokens = names.intersection(re.findall(r"\b[A-Za-z_]\w*\b", line))
        if tokens and not line.strip().startswith("//") and len(line) <= 200:
            relevant.append(line)
            names.difference_update(tokens)
            if not names or len(relevant) >= 8:
                break
    return "\n".join([*reversed(relevant), "/* surrounding context */", *before[-6:],
                      "/* editable body omitted */", *after[:6]])


def edit_contract(body):
    if re.search(r"\bmake_\w+2\s*\(\s*(\w+)\s*/\s*(\w+)\s*,\s*\1\s*%\s*\2\s*\)",body):
        return ("Preserve a bijection between the linear range and the two output axes. Find each "
                "axis extent in the signature and uses. Divide and take remainder by the extent "
                "of the new fastest axis. Preserve return axis order. Swapping fields alone fails.")
    return ("Keep each read in bounds and each output uniquely written. Preserve live-out variables, "
            "tail guards, dependent updates and rounding. Change executable operations inside the span "
            "only. Grid and block are fixed.")


# Only a single straight-line body. The header, enclosing guards, shared state and
# synchronization stay outside the editable span, even for the generated starting point.
_CONTROL = re.compile(r"[{}#?]|\b(?:if|else|for|while|do|switch|return|goto|break|continue|__shared__|"
                      r"__syncthreads\w*|__shfl\w*|__builtin_\w*barrier\w*|hlk_(?:block|wave)\w*|atomic\w*)\b")


def loop_slots(source):
    """Conservatively identify braced, line-delimited leaf loops inside the sole kernel."""
    if re.search(r"/\*|\\\s*\n|@(?:END_)?SLOT:", source):
        return {}
    lines = source.splitlines(keepends=True)
    clean = _strip_cpp_comments_and_strings(source).splitlines()
    entries = [i for i, line in enumerate(clean) if "__global__" in line]
    if len(entries) != 1 or len(lines) != len(clean):
        return {}
    slots = {}
    for i in range(entries[0]+1, len(lines)):
        if not re.fullmatch(r"\s*for\s*\([^{}]*\)\s*\{\s*", clean[i]):
            continue
        for j in range(i+1, len(lines)):
            if not re.fullmatch(r"\s*}\s*", clean[j]):
                if _CONTROL.search(clean[j]):
                    break
                continue
            body = "".join(lines[i+1:j])
            if len(body) <= 1536 and ";" in "\n".join(clean[i+1:j]):
                slots[PREFIX+str(i+1)] = dict(body=body, header=lines[i].strip(), start=i+1, end=j)
            break
    return slots


def patch_loop(source, slot, code):
    """Use the normal slot checker on an ephemeral view. Keep actual source marker-free."""
    span = loop_slots(source).get(slot)
    require(span is not None and len(code) <= 1536, "inactive or oversized loop body")
    _fragment(code)
    require(not _CONTROL.search(_strip_cpp_comments_and_strings(code)), "preserve straight-line loop scope")
    require(not re.search(r"/\*|@(?:END_)?SLOT:", code), "loop body cannot change region boundaries")
    lines = source.splitlines(keepends=True)
    first, last = "".join(lines[:span["start"]]), "".join(lines[span["end"]:])
    start, end = f"// @SLOT:{slot}\n", f"// @END_SLOT:{slot}\n"
    marked = first + start + span["body"] + end + last
    patched = apply_slot_patch(marked, slot, code).replace(start, "", 1).replace(end, "", 1)
    check_body_precision(patched)
    return patched


def replay_loop(before, after, slot):
    """Verify the forward edit from actual bytes, then undo just that same region."""
    span = loop_slots(before).get(slot)
    require(span is not None, "unknown parent loop")
    lines = before.splitlines(keepends=True)
    left, right = "".join(lines[:span["start"]]), "".join(lines[span["end"]:])
    body = after[len(left):-len(right)]
    require(patch_loop(before, slot, body) == after, "change outside editable loop")
    restored = after[:len(left)] + span["body"] + after[-len(right):]
    require(restored == before, "loop reversal failed")
    return restored


def local_variant(parent, locked, reply):
    """Called only for a validated hardware-arm slot reply against the live source."""
    slot, code = reply["slot_id"], reply["replacement_code"]
    require(locked["source"] == parent.source_sha256 and locked["mechanism"] == "slot_patch/"+slot
            and locked["context"].get("planner") == "hw_bottleneck"
            and locked["context"]["arm"] in ("M2", "M", "F", "S")
            and parent.primitive_id in ("generated_c0_body_scaffold", "custom_hip_patch"), "stale loop parent")
    variant = replace(parent, regime_id=locked["regime"], hip_source=patch_loop(parent.hip_source, slot, code),
                      primitive_id=parent.primitive_id+"+slot:"+slot,
                      parent_regime_source=locked["parent_bundle"], round_index=locked["round"])
    return variant, dict(slot_patch=True, slot_id=slot, code_sha12=sha256(code.encode()).hexdigest()[:12])
