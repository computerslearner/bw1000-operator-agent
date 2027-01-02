"""Q03. Model-only C0 proposals, bounded repair chains, and an immutable first success."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

from agent.hip_skeleton_agent import (
    GEN_CODER_SCHEMA, GEN_DEBUGGER_SCHEMA, SYSTEM_GEN_CODER, SYSTEM_GEN_DEBUGGER,
    GateOutcome, build_gen_coder_payload, materialize_generated_c0,
)
from optimization.hip_gfx936_library import _strip_cpp_comments_and_strings
from optimization.hip_multishape import initialize_portfolio_from_generated_hip
from optimization.hip_v7_preflight import preflight_hip_variant_v7
from runner.task_registry import get_task_adapter


def digest(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def save(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    with path.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(raw + "\n")


def schema_for(mode, repair=False):
    base = GEN_DEBUGGER_SCHEMA if repair else GEN_CODER_SCHEMA
    if mode == "raw":
        return base
    if mode != "body":
        raise ValueError("unsupported generation mode")
    props = {k: v for k, v in base["properties"].items() if k not in ("symbol", "hip_source")}
    props.update(device_helpers={"type": "string"}, kernel_body={"type": "string"})
    return {**base, "properties": props, "required": list(props)}


_BODY_PROMPT = (
    "The host already supplies the exact immutable signature and outer braces. kernel_body starts "
    "with the first local C++ statement. No extern C, no __global__, no signature or outer braces "
    "in kernel_body. Optional device_helpers go in their own field. Only #pragma unroll is allowed. "
    "The body uses pointer names from required_signature and shape macros directly. "
    "Provide block dimensions and all launch expressions. Use '1' on unused grid axes, "
    "'0' for dynamic shared memory when using static storage. "
)


def generation_prompt(mode, repair, task):
    prompt = SYSTEM_GEN_DEBUGGER if repair else SYSTEM_GEN_CODER
    if mode == "body":
        prompt = prompt.replace('Use the EXACT `extern "C" __global__ void <required_symbol>(...)` '
                                'pointer-only parameter list verbatim.', "Use the supplied ABI.")
        prompt = prompt.replace('Preserve the exact `extern "C" __global__ void <required_symbol>(...)` signature',
                                'Preserve the supplied ABI')
        prompt += (" " + _BODY_PROMPT + "Keep hypothesis or diagnosis under 40 words. "
                   "Write executable statements only in code fields, no comments or discussion. ")
    prompt += " " + _RULES
    if task == "reduce_sum_v1":
        prompt += (
            " Precision-critical signed sum: read numerics.reduction. Use a consistent additive "
            "residual representation at every merge. The stock scalar wave and "
            "block sum helpers lose rounding residuals. Avoid collapsing to a single float before "
            "the final store. Keep a bounded state: one high and one low FP32 component suffice. "
            "A low component may be rounded to FP32. Do not recursively compensate the residual, "
            "unroll merges by hand or generate numbered chains. Choose the parallel organization "
            "yourself. No FP64."
        )
    if task in ("softmax_v1", "layernorm_compat_v1", "rmsnorm_v1", "residual_rmsnorm_v1"):
        prompt += (
            " For row statistics, assess synchronization cost across row widths. Prefer wave-local "
            "ownership when it avoids redundant barriers and stays within register limits. A wave64 "
            "collective broadcasts to all its lanes. If multiple independent rows share a block, "
            "a block-wide reduction mixes their data. Handle inactive lanes with neutral values."
        )
    return prompt


_RULES = (
    "Use the declared precision, shapes and ABI. A block reduction helper takes one scalar "
    "per thread and a shared scratch array of 16 values, returns the result to all threads, "
    "and requires a 1D block of complete 64-lane waves participating uniformly. "
    "Do not return early from a subset of threads before a barrier. Give consecutive block "
    "collectives distinct shared arrays or insert __syncthreads() after consuming each result "
    "before scratch reuse. Keep explanations concise. "
    "Treat dimension names as compile-time HIP_DIM_* macros in C++, not kernel parameters. "
    "Only launch fields support ceildiv. In C++ use integer arithmetic. A block must contain "
    "a positive multiple of 64 threads (maximum 1024). Start with a simple, complete reference "
    "implementation. State the work assigned to a thread and bound it on the last tile. "
    "All listed hlk_* functions already exist. Do not emit declarations, definitions, includes "
    "or fallback implementations for them. Only call them. No inline assembly."
)


def numerical_contract(abi, shape_spec):
    """Expose only public arithmetic constraints and generic numerical primitives."""
    _, policy = get_task_adapter(abi.task_key).load_contract("all", shape_spec=shape_spec)
    data = {"tolerance": {k: policy["tolerance"][k] for k in ("atol", "rtol")},
            "check": "abs(candidate-reference) <= atol + rtol*abs(reference)"}
    if tuple(abi.axes) == ("M", "N"):
        data["row_access"] = (
            "A contiguous FP16 matrix has row stride 2*N bytes. Before vector access, guard "
            "each row pointer for the required alignment and cover the unaligned case with "
            "scalar accesses. Handle the tail separately. Derive loop trips and array bounds "
            "from HIP_DIM_N and the actual thread mapping."
        )
    if abi.task_key in ("layernorm_compat_v1", "softmax_v1"):
        data["synchronization"] = (
            "Treat each independent row as a unit of work. Minimize cross-wave barriers and redundant "
            "global reads, keeping enough rows in flight on both short and long inputs. If using two "
            "block collectives, give them separate scratch arrays or synchronize all threads after "
            "reading the first result and before reusing its scratch. A wave-only collective needs no "
            "block scratch. Each scratch is 16 floats. Static storage needs zero dynamic launch bytes."
        )
    if abi.task_key == "reduce_sum_v1":
        data["reduction"] = (
            "For long rows and cancellation, rounding error can enter at every level of a reduction. "
            "Thread-local compensation alone followed by an uncompensated wave or block sum can lose low bits. "
            "Do not drop residuals at thread, wave or block boundaries. Preserve FP32 throughout. "
            "Generic FP32 TwoSum semantics for a,b: s=a+b; z=s-a; e=(a-(s-z))+(b-z). "
            "Then s+e represents the exact sum. At a merge account for the residual of both inputs "
            "as well as the rounding of the merge itself. Use an additive residual convention for "
            "the entire tree. Quantities are represented by high + low, not high - low. "
            "No built-in compensated block primitive is provided."
        )
    if "K" in abi.axes:
        data["layout"] = (
            "Row-major A[M,K], B[K,N], output[M,N]. Prefer simple independent scalar outputs "
            "for this correctness stage. If using shared tiles, out-of-range threads must still "
            "participate in cooperative loads and barriers. Guard loads and final stores separately. "
            "Never return a partial block before synchronization. FP32 accumulation in increasing K."
        )
    return data


def _fragment(text, *, helpers=False):
    if not isinstance(text, str) or (not helpers and not text.strip()):
        raise ValueError("kernel body must be nonempty text")
    code = _strip_cpp_comments_and_strings(text)
    code = re.sub(r"(?m)^[ \t]*#[ \t]*pragma[ \t]+unroll(?:[ \t]+[1-9]\d*)?[ \t]*$", "", code)
    if not helpers:
        code = re.sub(r"\bextern\s+__shared__\s+(\w+\s+\w+\s*\[\s*\]\s*;)", r"__shared__ \1", code)
    if re.search(r"#|\b(?:extern|__global__|asm|__asm__)\b", code) or re.search(r"\\\s*\n", text):
        raise ValueError("disallowed directive or kernel entry in ABI fragment; only #pragma unroll is allowed")
    level = 0
    for ch in code:
        level += int(ch == "{") - int(ch == "}")
        if level < 0:
            raise ValueError("attempt to close immutable ABI shell")
    if level:
        raise ValueError("unbalanced fragment")
    if helpers and code.strip() and not re.search(r"\b__device__\b", code):
        raise ValueError("helpers must be device functions")
    return text.strip()


def check_body_precision(source):
    """Check explicit type escapes and unprotected reuse of a directly named block scratch."""
    code = _strip_cpp_comments_and_strings(source)
    if re.search(r"\b(?:double|float64_t|hlk_\w*_f64)\b", code):
        raise ValueError("FP32 contract forbids FP64 helpers and double accumulators")
    seen = {}
    for match in re.finditer(r"\bhlk_block_(?:sum|max)_f32\s*\([^;]*?,\s*(\w+)\s*\)", code):
        scratch = match[1]
        if scratch in seen and not re.search(r"\b__syncthreads\s*\(\s*\)", code[seen[scratch]:match.start()]):
            raise ValueError("use a separate shared array or synchronize after the first block collective")
        seen[scratch] = match.end()


def public_helpers(text, task=None):
    if task == "reduce_sum_v1":
        return ("Pre-included HIP helpers: float hlk_f16_to_f32(__half), bool hlk_is_aligned16(const void*). "
                "Native Wave64 shuffles use __shfl_down(float, offset, 64) or __shfl_xor(float, mask, 64). "
                "A scalar collective cannot propagate a two-component value automatically.")
    return text.replace("hlk_wave64_sum_f64(double), hlk_block_sum_f64(double, double* smem16), ", "")


def materialize(abi, response, mode, symbol):
    """No algorithm, launch or shape constant is inserted by the shell."""
    if any(not isinstance(response.get(k), str) or not response[k].strip()
           for k in ("grid_x_expr", "grid_y_expr", "grid_z_expr", "shared_bytes_expr")):
        raise ValueError("all launch expressions must be nonempty")
    if any(k not in response for k in ("block_x", "block_y", "block_z")):
        raise ValueError("all block dimensions must be supplied")
    if mode == "raw":
        if response.get("symbol") != symbol:
            raise ValueError("wrong entry symbol")
        source = response.get("hip_source", "")
        code = re.sub(r"/\*.*?\*/|//[^\n]*", " ", source, flags=re.S)
        signature = re.search(r'extern\s+"C"\s+__global__\s+void\s+' + re.escape(symbol)
                              + r'\s*\(([^()]*)\)\s*\{', code)
        expected = abi.expected_signature(symbol).split("(", 1)[1][:-1]
        def params(s):
            return re.findall(r"\w+|[*,&]", re.sub(r"\b__restrict__\b", "", s))
        if signature is None or params(signature.group(1)) != params(expected):
            raise ValueError("use the exact pointer names, types and order in required_signature")
        if re.search(r"(?m)^\s*#\s*(?:define|undef)\s+(?:HIP_|hlk_|__)", code):
            raise ValueError("immutable preamble redefinition")
        return materialize_generated_c0(required_symbol=symbol, response=response)[0]
    if mode != "body" or "symbol" in response or "hip_source" in response:
        raise ValueError("invalid scaffold response")
    helpers = _fragment(response.get("device_helpers", ""), helpers=True)
    body = _fragment(response.get("kernel_body"))
    source = helpers + "\n" + abi.expected_signature(symbol) + " {\n" + body + "\n}\n"
    check_body_precision(source)
    variant, _ = materialize_generated_c0(
        required_symbol=symbol, response={**response, "symbol": symbol, "hip_source": source})
    return replace(variant, primitive_id="generated_c0_body_scaffold")


def _reason(outcome):
    """Identify a repeated defect while excluding paths, line numbers and numeric drift."""
    msg = outcome.diagnostic
    if outcome.failed_stage == "gate0_preflight":
        try:
            return tuple(sorted({e["code"] for e in json.loads(msg)}))
        except (ValueError, KeyError, TypeError):
            pass
    if outcome.failed_stage.startswith("gate2"):
        return (msg.split(":", 1)[0], "nonfinite" if "nonfinite" in msg else "mismatch")
    return (re.split(r"(?:fatal )?error: ", msg, 1)[-1].strip().split("\n")[0][:180],)


def _public(outcome):
    diagnostic = outcome.diagnostic
    if outcome.failed_stage.startswith("gate2"):
        diagnostic = re.sub(r"(?<=\w)-s\d+\b", "", diagnostic)
    if outcome.failed_stage == "gate0_preflight":
        try:
            raw = json.loads(diagnostic)
            unique = {e["code"]: e for e in reversed(raw)}
            diagnostic = json.dumps(list(unique.values())[:8])
        except (TypeError, KeyError, ValueError):
            pass
    if outcome.failed_stage.startswith("gate1"):
        diagnostic = re.sub(r"/[^\s:]+/([^/\s:]+\.hip)", r"\1", diagnostic)
    return {"stage": outcome.failed_stage, "diagnostic": diagnostic[:1800]}


def generate(*, engine, transport, rows, out: Path, mode="body", full_check, max_tokens=4096):
    """Run at most (seed + 2 repairs) + (clean seed + 1 repair). No access to B.

    full_check validates the published bundle on the registered domain, then returns
    its receipt. An infrastructure exception stops the chain instead of buying a retry.
    """
    abi = engine.abi
    symbol = abi.task_key + "_c0_hip"
    common = build_gen_coder_payload(task_key=abi.task_key, abi=abi, shapes=rows, required_symbol=symbol)
    common["helpers"] = public_helpers(common["helpers"], abi.task_key)
    common["task_hash"] = abi.task_hash
    common["generation_mode"] = mode
    common["numerics"] = numerical_contract(abi, engine.shape_spec)
    schema_for(mode)
    out.mkdir(parents=True, exist_ok=False)
    record = {"mode": mode, "task_key": abi.task_key, "task_hash": abi.task_hash,
              "status": "failed", "autonomous": False, "attempts": [], "best_draft": None}
    best = -1
    for chain, count in enumerate((3, 2)):
        failed = None
        reasons = set()
        for step in range(count):
            repair = step > 0
            label = f"chain-{chain}/proposal-{step}"
            folder = out / label
            role = "gen_debugger" if repair else "gen_coder"
            prompt = generation_prompt(mode, repair, abi.task_key)
            payload = {**common, "chain": chain, "step": step}
            if repair:
                payload.update(failed)
            elif chain:
                payload["instruction"] = "Start independently from the unchanged mathematical contract."
            attempt = {"path": label, "kind": "repair" if repair else ("restart" if chain else "seed"),
                       "payload_hash": digest(payload)}
            record["attempts"].append(attempt)
            try:
                reply = transport.invoke(role=role, system_prompt=prompt,
                                         user_payload=payload, schema=schema_for(mode, repair),
                                         receipt_dir=folder, max_tokens=max_tokens)
            except (TimeoutError, RuntimeError, OSError, ValueError) as exc:
                state = folder / "request-state.json"
                status = json.loads(state.read_bytes()) if state.is_file() else {}
                reason = ("truncated" if "truncated" in str(exc) else
                          "budget" if getattr(exc, "budget", False) else
                          "malformed_response" if isinstance(exc, ValueError) else "service_error")
                attempt.update(status=reason, prompt_tokens=status.get("prompt_tokens"),
                               completion_tokens=status.get("completion_tokens"))
                if (reason == "truncated" and chain == 0 and status.get("status") == "model_output_truncated"
                        and status.get("finish_reason") == "length"
                        and all(type(attempt[k]) is int and attempt[k] > 0
                                for k in ("prompt_tokens", "completion_tokens"))):
                    # Spend the one pre-existing clean restart. Never repair partial text and
                    # never retry if transport or usage is uncertain.
                    attempt["chain_stop"] = "charged_truncation"
                    break
                record["status"] = reason
                save(out / "generation.json", record)
                return None, record
            response = reply.parsed
            attempt.update(response_hash=digest(response), prompt_tokens=reply.prompt_tokens,
                           completion_tokens=reply.completion_tokens)
            try:
                variant = materialize(abi, response, mode, symbol)
            except (TypeError, ValueError) as exc:
                outcome = GateOutcome(False, "gate0_materialize", str(exc))
            else:
                attempt["source_hash"] = variant.source_sha256
                gate = preflight_hip_variant_v7(abi, variant, rows)
                if gate.passed:
                    outcome = engine.validate_generated_c0(task_key=abi.task_key, rows=rows,
                                                           variant=variant, work_dir=folder / "validation")
                else:
                    outcome = GateOutcome(False, "gate0_preflight", json.dumps(gate.errors))
                if outcome.passed:
                    portfolio = initialize_portfolio_from_generated_hip(
                        abi.task_key, abi, variant, shape_spec=engine.shape_spec)
                    receipt, outcome = full_check(portfolio, folder / "published")
                    if outcome.passed:
                        attempt.update(status="accepted", receipt=receipt)
                        record.update(status="passed", autonomous=True, accepted=label,
                                      candidate_id=receipt["candidate_id"])
                        save(out / "generation.json", record)
                        return portfolio, record
            attempt.update(status="rejected", **_public(outcome))
            rank = {"gate0_materialize": 0, "gate0_preflight": 1, "gate1_compile": 2,
                    "gate2_correctness": 3, "gate2_published": 4}.get(outcome.failed_stage, 0)
            if rank > best:
                best, record["best_draft"] = rank, label
            reason = (outcome.failed_stage, _reason(outcome))
            if reason in reasons:
                attempt["chain_stop"] = "repeated_defect"
                break
            reasons.add(reason)
            failed = {"failed_stage": outcome.failed_stage, "failure_diagnostic": attempt["diagnostic"],
                      "failing_launch": {k: v for k, v in response.items() if k.startswith(("grid_", "block_", "shared_"))},
                      "failing_source": {k: response[k] for k in ("hip_source", "kernel_body", "device_helpers")
                                         if k in response}, "failure_id": attempt["response_hash"],
                      "repairs_left": count - step - 1}
    save(out / "generation.json", record)
    return None, record
