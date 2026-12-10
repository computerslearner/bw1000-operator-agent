"""First-response guidance for independent, correctness-first TileLang sources."""

COMMON = (
    "Produce a short, complete first implementation. Choose the easiest computation "
    "to check against the contract. Explicitly cover tail indices and every output. "
    "A slow implementation is acceptable. Use the registered build ABI and public API."
)
GUIDES = {
    "swiglu_fp16_v1": "Follow the input order, activate the gate in FP32 and round once after multiplication.",
    "add_relu_fp16_v1": "Map independent outputs directly, respect the required addition precision, then apply the activation and store.",
    "reduce_sum_v1": "Assign independent output rows and explicitly accumulate their valid columns in the required dtype. Prefer a simple serial row traversal.",
    "softmax_v1": "Prefer independent rows and straightforward passes for the row maximum, stable exponential sum, and normalized output.",
    "rmsnorm_v1": "Prefer independent rows and explicit passes for the sum of squares and normalization, respecting the contract epsilon and conversions.",
    "layernorm_compat_v1": "Compute a row mean, then centered squared differences, then normalize and apply the specified affine transform. Use the contract accumulation precision.",
    "residual_rmsnorm_v1": "Prefer explicit row passes. Follow the contract when adding the residual and converting the intermediate before RMS normalization and scaling.",
}
MATRIX = (
    "Map independent output elements, traverse K explicitly in order, and accumulate "
    "in FP32. Prefer ordinary loads, multiplies and additions. Avoid matrix intrinsics, "
    "pipelining and cross-thread reductions for the first implementation."
)
GUIDES["matmul_v1"] = MATRIX
GUIDES["matmul_bias_silu_v1"] = MATRIX + (
    " Round the projected value to FP16, add bias in FP32 and round to FP16 again, "
    "then evaluate SiLU in FP32 and write the contract output."
)


def first_request_payload(payload, strategy):
    if strategy is None:
        return payload
    if isinstance(strategy, dict) and strategy.get("mode") == "projection_checked_v1":
        from agent.generation_joint_projection import first_draft_context
        return first_draft_context(payload, strategy)
    if strategy == "compact_module_v1":
        if "previous_result" in payload:
            return payload
        return {**payload, "first_draft_guidance": (
            "Write the imports, the required build function, and one complete implementation in final. "
            "Finish at the end of the module. Keep planning in the thinking channel. "
            "Omit examples, benchmarks, alternative implementations and a prose walkthrough."
        )}
    if strategy != "simple_v1":
        raise ValueError(f"unsupported first-draft strategy: {strategy}")
    if "previous_result" in payload:
        return payload
    task = payload["task"]["task_key"]
    return {**payload, "first_draft_guidance": COMMON + " " + GUIDES[task]}
