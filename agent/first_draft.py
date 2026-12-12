"""First-response guidance for independent, correctness-first TileLang sources."""

SEMANTICS = {
    "add_relu_fp16_v1": "先以 FP32 相加，和舍入 FP16，再做 ReLU。逐元素覆盖尾部。",
    "reduce_sum_v1": "每行只归约有效列，每项恰好一次。以 FP32 累加并写出 FP32 的 [M,1]。",
    "softmax_v1": "沿每行有效列做稳定 FP32 softmax。填充列不能贡献最大值或指数和，最后舍入 FP16。",
    "rmsnorm_v1": "每行在 FP32 求平方和，除以有效列数 N，加 1e-5 后取倒平方根，再逐列乘 gamma，最后舍入 FP16。",
    "layernorm_compat_v1": "按行求总体方差，分母为有效列数 N，加 1e-5。FP32 归一化及逐列 gamma、beta 仿射后舍入 FP16。",
    "residual_rmsnorm_v1": "x 与 residual 在 FP32 相加后舍入 FP16。平方和与归一化分子必须使用同一舍入值。按有效 N 求均方，加 1e-5，逐列乘 gamma 后舍入 FP16。",
    "matmul_v1": "入口轴序为 M,N,K。A[M,K] 乘 B[K,N]，完整 K 维在 FP32 累加，写回 FP16。M/N/K 各自的尾块都须有效。BW1000 gfx936 的中大形状主乘法采用合法 MMAC 路径（如 T.gemm），保持 FP16 输入和 FP32 累加；交付后须按实际分派、加载核符号及主 K 循环反汇编验收。小形状与必要标量边界对照独立计时。",
    "matmul_bias_silu_v1": "A[M,K] 乘 B[K,N]，全部 K 项用 FP32 累加，先舍入 FP16。再以 FP32 加逐列 bias 并第二次舍入 FP16，最后以 FP32 做 SiLU 后写回 FP16。",
    "swiglu_fp16_v1": "按 gate、up 次序读入，仅对 gate 用 FP32 做 SiLU，与 up 在 FP32 相乘后舍入 FP16。",
}

# Public development observations. A failure from optimization is labelled as such.
# A witness or a plausible defect alone does not qualify as an observed failure.
TRUNCATION = ("P2 八题生成验收", "生成回复连续三次截断，未交付完整模块。先完成单一可调用实现，省去备选实现和性能讨论。")
OBSERVED_FAILURES = {
    "matmul_v1": TRUNCATION,
    "reduce_sum_v1": TRUNCATION,
    "add_relu_fp16_v1": ("K.7 / 34817 第二稿", "设备编译在两个 __half 操作数的 max 重载处报二义性。保留加法的 FP16 舍入点，比较的操作数类型要明确。"),
    "layernorm_compat_v1": ("LayerNorm 原 D06 生成首稿复核", "用 E[x²]−E[x]² 计算近常量行的方差发生抵消并超差。选择数值稳定的方差计算。"),
    "residual_rmsnorm_v1": ("residual02 / 优化种子 277", "多行归约在局部变量 acc 的定义作用域外读它，编译失败，首次修复重复此错。核对定义与消费的作用域。"),
    "matmul_bias_silu_v1": ("F0 模型优化补丁 / 两处舍入见证", "候选通过常规开发检查，但单非零乘积探针暴露跳过中间舍入。逐项核对点积及加 bias 后的两个转换。"),
}


def semantic_guidance(task):
    if task not in SEMANTICS:
        raise ValueError(f"no public semantic guidance for {task}")
    result = {"version": "public_v1", "semantics": SEMANTICS[task]}
    if task in OBSERVED_FAILURES:
        source, observation = OBSERVED_FAILURES[task]
        result["public_failure"] = {"source": source, "observation": observation}
    return result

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
GUIDES["matmul_v1"] = (
    "Use a short legal BW1000 gfx936 MMAC implementation (for example T.gemm) "
    "for the matrix main loop, with FP16 inputs and FP32 accumulation. Cover "
    "every valid M/N/K tail by zero padding and bounded output stores. Keep "
    "the first module complete and avoid speculative optimizations. Check the "
    "actual loaded kernel and K loop for MMAC after compilation; scalar paths "
    "are limited to explanatory or necessary boundary controls."
)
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
