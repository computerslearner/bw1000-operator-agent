"""Task-specific public optimization priors for BW1000 source campaigns."""
import hashlib
import json
from pathlib import Path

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


def staged_prior(task_key):
    if task_key not in FAMILIES:
        raise ValueError(f"no staged optimization guidance registered for {task_key}")
    family = FAMILIES[task_key]
    path = Path(__file__).resolve().parents[1] / ".agents/skills/bw1000-operator-optimization/references/rounds-v1.json"
    data = json.loads(path.read_bytes())
    guide = {key: data[key] for key in ("instruction", "repair", "scope")}
    guide.update(data["families"][family])
    return {"mode": "staged_v1", "family": family, "guide": guide,
            "sha256": hashlib.sha256(json.dumps(guide, sort_keys=True).encode()).hexdigest()}


def round_prior(prior, payload):
    """Route using only the same history and action permissions visible to this arm."""
    guide = prior["guide"]
    if hashlib.sha256(json.dumps(guide, sort_keys=True).encode()).hexdigest() != prior["sha256"]:
        raise ValueError("frozen staged operator guidance changed")
    phase = "mapping"
    tested = set()
    for event in payload["history"]:
        result = event["result"]
        if event["kind"] == "duplicate":
            phase = "scope"
        if event["kind"] == "operation_failed" and isinstance(result, dict) and result.get("stage") == "compile":
            phase = "repair"
        if event["kind"] != "patch_result":
            continue
        graph = result.get("device_change", {})
        if result.get("evaluation_failure"):
            phase = "repair"
        elif graph.get("equivalent_to") or graph.get("target_scope", {}).get("matches") is False:
            phase = "scope"
        elif graph.get("changed_shapes") and result.get("correctness") == "provisional_pass":
            tested.add(event["candidate_id"])
            phase = "tiling" if len(tested) == 1 else "memory"
    if payload.get("repair_target"):
        phase = "repair"
    return {"mode": prior["mode"], "family": prior["family"], "sha256": prior["sha256"],
            "stage": phase, "guidance": guide[phase], "instruction": guide["instruction"]}
