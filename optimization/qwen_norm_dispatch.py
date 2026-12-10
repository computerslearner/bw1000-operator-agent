"""Opt-in BF16 RMSNorm dispatch for controlled Qwen2 inference on gfx936."""
import ctypes as C
from contextlib import contextmanager
from pathlib import Path
import torch


class FusedQwenNorm:
    def __init__(self, library, symbol="fused_launch"):
        self.library = C.CDLL(str(Path(library).resolve()))
        self.launch = getattr(self.library, symbol)
        self.launch.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_float, C.c_void_p]
        self.launch.restype = C.c_int

    def forward(self, original, weight, rows):
        def run(x):
            if (not torch.is_inference_mode_enabled() or x.ndim != 3 or x.shape[0] != 1
                    or x.shape[1] not in rows or x.shape[2] != 3584
                    or x.dtype != torch.bfloat16 or x.device != weight.device or not x.is_contiguous()
                    or not weight.is_contiguous() or weight.dtype != x.dtype):
                return original(x)
            with torch.cuda.device(x.device):
                y = torch.empty_like(x)
                rc = self.launch(x.data_ptr(), weight.data_ptr(), y.data_ptr(), x.shape[1],
                                 1e-6, torch.cuda.current_stream(x.device).cuda_stream)
                if rc:
                    raise RuntimeError(f"fused RMSNorm launch failed with HIP status {rc}")
                return y
        return run


@contextmanager
def use_fused_norm(model, library, *, rows, sites=("post",), symbol="fused_launch"):
    """Temporarily replace selected RMSNorm calls. The caller specifies validated row counts."""
    sites = frozenset(sites)
    rows = frozenset(rows)
    if not sites or not sites <= {"input", "post", "final"}:
        raise ValueError("expected input, post or final normalization sites")
    if not rows or any(type(m) is not int or not 0 < m < 2**31 for m in rows):
        raise ValueError("expected positive row counts in the HIP launcher range")
    if model.training or model.config.model_type != "qwen2" or model.config.hidden_size != 3584:
        raise ValueError("expected a Qwen2 eval model with hidden size 3584")
    op = FusedQwenNorm(library, symbol)
    modules = []
    for layer in model.model.layers:
        if "input" in sites:
            modules.append(layer.input_layernorm)
        if "post" in sites:
            modules.append(layer.post_attention_layernorm)
    if "final" in sites:
        modules.append(model.model.norm)
    restored = []
    try:
        for module in modules:
            w = module.weight
            if (module.__class__.__name__ != "Qwen2RMSNorm" or module.variance_epsilon != 1e-6
                    or w.shape != (3584,) or w.dtype != torch.bfloat16 or w.device.type != "cuda"
                    or torch.cuda.get_device_properties(w.device).gcnArchName.split(":")[0] != "gfx936"):
                raise ValueError("module differs from the verified Qwen BF16 contract")
            restored.append((module, module.__dict__.get("forward"), "forward" in module.__dict__))
            module.forward = op.forward(module.forward, w, rows)
        yield
    finally:
        for module, previous, had_override in reversed(restored):
            if had_override:
                module.forward = previous
            else:
                del module.forward


@contextmanager
def use_decode_fused_norm(model, library=None):
    """Opt in to the single-row gfx936 decode kernel validated with long Qwen requests.

    Older callers can still pass their old library. Legacy builds lack the ordered
    reduction entry point and fall back to the model's original normalization.
    """
    if library is None:
        from runner.contract import ROOT
        library = ROOT / "results/engineering/operator_skills/depth10/long_exact/phase0/fused.so"
    symbol = "qwen_decode_ordered_launch"
    if not hasattr(C.CDLL(str(Path(library).resolve())), symbol):
        yield
        return
    with use_fused_norm(model, library, rows=(1,), sites=("input", "post", "final"), symbol=symbol):
        yield
