"""Task-specific public optimization priors for BW1000 source campaigns."""
import hashlib

from runner.contract import ROOT


FAMILIES = {
    "add_relu_fp16_v1": "elementwise",
    "add_relu_fp32_v1": "elementwise",
    "op01_f32_weekly_v2": "elementwise",
    "silu_fp16_dev_v1": "elementwise",
    "reduce_sum_v1": "reduce-sum",
    "op02_f32_weekly_v2": "reduce-sum",
    "softmax_v1": "softmax",
    "rmsnorm_v1": "rmsnorm",
    "qwen2_post_attention_rmsnorm_bf16": "qwen2-rmsnorm-bf16",
    "layernorm_compat_v1": "layernorm",
    "matmul_v1": "matmul",
    "residual_rmsnorm_v1": "residual-rmsnorm",
    "matmul_bias_silu_v1": "matmul-bias-silu",
}


def operator_prior(task_key):
    """Freeze precisely the guidance that the current task will show the model."""
    if task_key not in FAMILIES:
        raise ValueError(f"no BW1000 optimization skill registered for {task_key}")
    family = FAMILIES[task_key]
    path = ROOT / ".agents/skills/bw1000-operator-optimization/references" / (family + ".md")
    data = path.read_bytes()
    return {
        "family": family,
        "sha256": hashlib.sha256(data).hexdigest(),
        "guidance": data.decode("utf-8"),
    }
