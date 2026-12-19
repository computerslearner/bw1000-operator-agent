"""Task-specific public optimization priors for BW1000 source campaigns."""
import hashlib
from typing import Any, Mapping

from runner.contract import ROOT


FAMILIES = {
    "add_relu_fp16_v1": "elementwise",
    "add_relu_fp32_v1": "elementwise",
    "op01_f32_weekly_v2": "elementwise",
    "silu_fp16_dev_v1": "elementwise",
    "swiglu_fp16_v1": "swiglu",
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


OPERATOR_CONSTRAINTS = {
    "swiglu": {
        "allowed_axes": ["threads", "vector_width", "fusion"],
        "locked_semantics": ["gate_up_order", "fp32_activation_product", "single_fp16_rounding", "output_shape"],
        "mechanism_order": ["memory_supply", "launch_overhead", "parallelism", "tail_handling"],
        "failure_checks": ["tail_element", "activation_extremes", "inplace_alias", "row_stride"],
    },
    "reduce-sum": {
        "allowed_axes": ["threads", "rows_per_block", "vector_width", "LDS_layout"],
        "locked_semantics": ["accumulation_dtype", "output_shape", "tail_mask"],
        "mechanism_order": ["parallelism", "memory_supply", "resource_pressure", "tail_handling"],
        "failure_checks": ["cancellation", "tail_column", "one_row", "output_lifecycle"],
    },
    "softmax": {
        "allowed_axes": ["threads", "rows_per_block", "vector_width", "LDS_layout", "pipeline_depth", "exponential_storage", "reduction_structure"],
        "locked_semantics": ["stable_max_sum_order", "accumulation_dtype", "tail_mask", "output_shape"],
        "mechanism_order": ["parallelism", "memory_supply", "resource_pressure", "tail_handling"],
        "failure_checks": ["large_logits", "cancellation", "tail_column", "row_sum"],
    },
    "rmsnorm": {
        "allowed_axes": ["threads", "rows_per_block", "vector_width", "LDS_layout"],
        "locked_semantics": ["fp32_square_sum", "epsilon", "weight_broadcast", "output_shape"],
        "mechanism_order": ["parallelism", "memory_supply", "resource_pressure", "tail_handling"],
        "failure_checks": ["near_zero_row", "large_row", "tail_width", "weight_lifetime"],
    },
    "qwen2-rmsnorm-bf16": {
        "allowed_axes": ["threads", "rows_per_block", "vector_width", "LDS_layout", "fusion"],
        "locked_semantics": ["bf16_input_rounding", "fp32_square_sum", "epsilon", "weight_broadcast"],
        "mechanism_order": ["parallelism", "memory_supply", "resource_pressure", "tail_handling"],
        "failure_checks": ["bf16_rounding", "near_zero_row", "tail_width", "residual_lifetime"],
    },
    "layernorm": {
        "allowed_axes": ["threads", "rows_per_block", "lane_mapping", "LDS_layout", "pipeline_depth"],
        "locked_semantics": ["centered_variance", "mean_order", "epsilon", "output_shape"],
        "mechanism_order": ["parallelism", "resource_pressure", "memory_supply", "tail_handling"],
        "failure_checks": ["cancellation", "constant_row", "tail_column", "variance_nonnegative"],
    },
    "residual-rmsnorm": {
        "allowed_axes": ["threads", "rows_per_block", "vector_width", "fusion", "LDS_layout"],
        "locked_semantics": ["residual_rounding_boundary", "fp32_square_sum", "epsilon", "output_shape"],
        "mechanism_order": ["memory_supply", "parallelism", "resource_pressure", "tail_handling"],
        "failure_checks": ["U_lifetime", "residual_alias", "near_zero_row", "tail_width"],
    },
    "elementwise": {
        "allowed_axes": ["threads", "vector_width", "fusion"],
        "locked_semantics": ["dtype", "tail_mask", "output_shape", "input_lifetime"],
        "mechanism_order": ["memory_supply", "launch_overhead", "parallelism", "tail_handling"],
        "failure_checks": ["tail_element", "inplace_alias", "activation_boundary"],
    },
    "matmul": {
        "allowed_axes": ["BM", "BN", "BK", "threads", "LDS_layout", "pipeline_depth"],
        "locked_semantics": ["fp32_accumulation", "output_rounding", "layout", "output_shape"],
        "mechanism_order": ["isa_path", "resource_pressure", "memory_supply", "parallelism", "tail_handling"],
        "failure_checks": ["M_tail", "N_tail", "K_tail", "device_mmac_path"],
    },
    "matmul-bias-silu": {
        "allowed_axes": ["BM", "BN", "BK", "threads", "LDS_layout", "fusion", "pipeline_depth"],
        "locked_semantics": ["fp32_accumulation", "bias_broadcast", "silu_order", "output_rounding"],
        "mechanism_order": ["isa_path", "memory_supply", "launch_overhead", "resource_pressure", "tail_handling"],
        "failure_checks": ["epilogue_rounding", "M_tail", "N_tail", "K_tail", "bias_lifetime"],
    },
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


# A proposal may change one mechanism family in a round.  These names are
# intentionally shared by the route selector and the decision validator so a
# model cannot hide several independent changes behind a free-form sentence.
MECHANISMS = (
    "isa_path", "resource_pressure", "memory_supply", "parallelism",
    "launch_overhead", "tail_handling", "reduction_structure", "fusion", "measurement",
)


def hardware_route(task_key: str, snapshot: Mapping[str, Any] | None,
                   *, shape: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Select a small, machine-readable BW1000 route for one proposal.

    The route is a planning prior.  It never turns a missing dynamic counter
    into a measured value.  The model still has to compile, inspect and time
    the selected candidate before a route can be accepted.
    """
    identity = snapshot.get("identity", {}) if isinstance(snapshot, Mapping) else {}
    limits = snapshot.get("limits", {}) if isinstance(snapshot, Mapping) else {}
    dynamic = snapshot.get("kernel_dynamic", {}) if isinstance(snapshot, Mapping) else {}
    arch = str(identity.get("arch_family") or identity.get("arch") or "unknown")
    wavefront = identity.get("wavefront_size")
    max_threads = limits.get("max_threads_per_block")
    lds_block = limits.get("lds_bytes_per_block")
    registers_block = limits.get("registers_per_block")
    task_family = FAMILIES.get(task_key, "unknown")

    if task_family in {"matmul", "matmul-bias-silu"}:
        route = "isa_path" if arch == "gfx936" else "measurement"
        mechanisms = ["isa_path", "resource_pressure", "memory_supply", "parallelism",
                      "tail_handling", "measurement"]
        if task_family == "matmul-bias-silu":
            mechanisms.insert(1, "fusion")
        direction = (
            "Compile and disassemble a gfx936 FP16 path before attributing a gain to MMAC. "
            "Keep static MMAC opcode evidence separate from dynamic execution counters."
            if route == "isa_path" else
            "Obtain a target-specific matrix instruction probe before selecting an ISA path."
        )
    elif task_family in {"reduce-sum", "softmax", "rmsnorm", "layernorm", "residual-rmsnorm"}:
        route = "resource_pressure"
        mechanisms = ["resource_pressure", "memory_supply", "parallelism", "reduction_structure",
                      "tail_handling", "measurement"]
        if task_family == "residual-rmsnorm":
            mechanisms.insert(0, "fusion")
        direction = "Use wavefront, LDS and register limits to choose a reduction and reuse strategy."
    else:
        route = "memory_supply"
        mechanisms = ["memory_supply", "parallelism", "launch_overhead", "tail_handling", "measurement"]
        if task_family == "swiglu":
            mechanisms.insert(0, "fusion")
        direction = "Use the memory path and launch geometry measured for the current device."

    unknown_dynamic = sorted(key for key, value in dynamic.items() if value is None)
    constraints = OPERATOR_CONSTRAINTS.get(task_family, {})
    return {
        "task_family": task_family,
        "selected_route": route,
        "allowed_mechanisms": mechanisms,
        "direction": direction,
        "device_constraints": {
            "arch_family": arch,
            "wavefront_size": wavefront,
            "max_threads_per_block": max_threads,
            "lds_bytes_per_block": lds_block,
            "registers_per_block": registers_block,
        },
        "unknown_dynamic_fields": unknown_dynamic,
        "operator_constraints": constraints,
        "single_change_axes": ["BM", "BN", "BK", "threads", "LDS_layout", "pipeline_depth", "vector_width", "rows_per_block", "lane_mapping", "fusion"],
        "bottleneck_kinds": ["launch_overhead", "parallelism", "memory_supply", "resource_pressure", "isa_path", "tail_handling", "reduction", "fusion_lifetime"],
        "shape": dict(shape) if isinstance(shape, Mapping) else None,
        "status": "hardware_bound" if snapshot else "hardware_unknown",
    }
