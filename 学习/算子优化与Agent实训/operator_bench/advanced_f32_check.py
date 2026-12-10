"""Correctness checks for the weekly-v2.0 three-task implementation."""

import torch
import hashlib
from pathlib import Path

from .advanced_f32_cuda import load_advanced_f32_cuda
from .advanced_f32_reference import (
    configure_cuda_precision,
    ref_matmul_f32,
    ref_softmax_f32,
    ref_rmsnorm_f32,
    ref_layer_norm,
    ref_matmul_bias_silu,
    ref_matmul_bias_silu_stages,
    ref_residual_rms_norm,
    ref_residual_rms_norm_stages,
)


MATMUL_BK = {"matmul_f32_bk16": 16, "matmul_f32_bk32": 32,
             "matmul_f32_row_bk16": 16, "matmul_f32_row_bk32": 32}
MATMUL_LAYOUT = {"matmul_f32_tiled": "legacy_row_col", "matmul_f32_bk16": "linear",
                 "matmul_f32_bk32": "linear", "matmul_f32_row_bk16": "row_col", "matmul_f32_row_bk32": "row_col"}
MATMUL_TASKS = ("matmul_f32", "matmul_f32_tiled") + tuple(MATMUL_BK)
MATMUL_SHAPES = ((16,32,24), (17,33,19), (64,64,64), (128,256,64),
                 (64,256,128), (128,1024,128), (127,257,129), (256,512,256))
TASKS = MATMUL_TASKS + ("softmax_f32", "rmsnorm_f32", "layer_norm", "matmul_bias_silu", "residual_rms_norm")
SHAPES = {task: MATMUL_SHAPES for task in MATMUL_TASKS}
SHAPES.update({
    "rmsnorm_f32": ((4, 64), (3, 33), (2, 1003), (128, 1024),
                    (1, 4097), (128, 4097), (4, 16384), (256, 256)),
    "softmax_f32": ((4, 64), (3, 33), (2, 1003), (128, 1024),
                    (1, 4097), (128, 4097), (4, 16384), (256, 256)),
    "layer_norm": ((4, 64), (3, 33), (128, 1024)),
    "matmul_bias_silu": ((16, 32, 24), (17, 33, 19), (128, 1024, 128)),
    "residual_rms_norm": ((4, 64), (3, 33), (128, 4097)),
})
ATOL_RTOL = {"rmsnorm_f32": (1e-5, 1e-5), "softmax_f32": (1e-5, 1e-5), "layer_norm": (1e-5, 1e-5), "matmul_bias_silu": (1e-3, 1e-3),
             "residual_rms_norm": (1e-3, 1e-3)}

ATOL_RTOL.update({task: (1e-4, 1e-4) for task in MATMUL_TASKS})


def _generator(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def _uniform(shape, generator, low=-1.0, high=1.0, dtype=torch.float32):
    return (torch.rand(shape, generator=generator, dtype=torch.float32) * (high - low) + low).to(dtype)


def _inputs(task, shape, seed, device):
    generator = _generator(seed)
    if task in MATMUL_TASKS:
        m, k, n = shape
        return _uniform((m, k), generator).to(device), _uniform((k, n), generator).to(device)
    if task == "softmax_f32":
        return (_uniform(shape, generator).to(device),)
    if task == "rmsnorm_f32":
        x = _uniform(shape, generator)
        gamma = _uniform((shape[1],), generator, 0.5, 1.5)
        return x.to(device), gamma.to(device)
    if task == "layer_norm":
        rows, cols = shape
        x = _uniform((rows, cols), generator)
        gamma = _uniform((cols,), generator, 0.5, 1.5)
        beta = _uniform((cols,), generator, -0.5, 0.5)
        return tuple(t.to(device) for t in (x, gamma, beta))
    if task == "matmul_bias_silu":
        m, k, n = shape
        a = _uniform((m, k), generator, dtype=torch.float16)
        b = _uniform((k, n), generator, dtype=torch.float16)
        bias = _uniform((n,), generator, -0.5, 0.5, dtype=torch.float16)
        return tuple(t.to(device) for t in (a, b, bias))
    rows, cols = shape
    x = _uniform((rows, cols), generator, dtype=torch.float16)
    residual = _uniform((rows, cols), generator, dtype=torch.float16)
    gamma = _uniform((cols,), generator, 0.5, 1.5, dtype=torch.float16)
    return tuple(t.to(device) for t in (x, residual, gamma))


def _call(task, module, args, block):
    return getattr(module, task)(*args, block)


def _reference(task, args):
    if task in MATMUL_TASKS:
        return ref_matmul_f32(*args)
    if task == "rmsnorm_f32":
        return ref_rmsnorm_f32(*args)
    if task == "softmax_f32":
        return ref_softmax_f32(*args)
    if task == "layer_norm":
        return ref_layer_norm(*args)
    if task == "matmul_bias_silu":
        return ref_matmul_bias_silu(*args)
    return ref_residual_rms_norm(*args)


def _special_inputs(task, device):
    if task == "layer_norm":
        cols = 33
        x = torch.tensor([[-3.0] * cols, [0.0] * cols, [5.0] * cols], device=device)
        gamma = torch.linspace(0.5, 1.5, cols, device=device)
        beta = torch.linspace(-0.25, 0.25, cols, device=device)
        return [(x, gamma, beta)]
    if task == "matmul_bias_silu":
        a = torch.zeros((17, 33), device=device, dtype=torch.float16)
        b = torch.ones((33, 19), device=device, dtype=torch.float16)
        bias = torch.linspace(-0.5, 0.5, 19, device=device, dtype=torch.float16)
        rounding_a = torch.tensor([[1.0]], device=device, dtype=torch.float16)
        rounding_b = torch.tensor([[1.0, 2048.0]], device=device, dtype=torch.float16)
        rounding_bias = torch.tensor([2 ** -11, 1.0], device=device, dtype=torch.float16)
        return [(a, b, bias), (rounding_a, rounding_b, rounding_bias)]
    zeros = torch.zeros((3, 33), device=device, dtype=torch.float16)
    gamma = torch.ones(33, device=device, dtype=torch.float16)
    x = torch.tensor([[2048.0, 1.0, 0.0] + [0.0] * 30], device=device, dtype=torch.float16)
    residual = torch.tensor([[1.0, 0.0, 0.0] + [0.0] * 30], device=device, dtype=torch.float16)
    return [(zeros, zeros.clone(), gamma), (x, residual, gamma)]


def _softmax_cases():
    for index, shape in enumerate(SHAPES["softmax_f32"], 1):
        for seed in (2026, 2027):
            yield f"R{index:02d}-random-{seed}", seed, _inputs("softmax_f32", shape, seed, "cpu")[0]
    x = _inputs("softmax_f32", (3, 33), 2026, "cpu")[0]
    yield "R02-row_shift-2026", 2026, x + torch.tensor([-1000., 0., 1000.])[:, None]
    spike = torch.full((2, 1003), -20., dtype=torch.float32)
    for row in range(2):
        spike[row, (7 * row + 3) % 1003] = 20.
    yield "R03-spike", None, spike
    yield "R01-constant", None, torch.zeros((4, 64), dtype=torch.float32)


def _check_fp32_case(candidate, reference, cpu_args, device, input_file=None, atol=1e-5, rtol=1e-5,
                     output_dtype=torch.float32):
    # Independent copies prevent candidate writes from corrupting the reference.
    args = tuple(t.to(device).clone() for t in cpu_args)
    reference_args = tuple(t.to(device).clone() for t in cpu_args)
    before = tuple(t.clone() for t in args)
    x = args[0]
    expected = reference(*reference_args)
    result = candidate(*args)
    if device == "cuda":
        torch.cuda.synchronize()
    if not isinstance(result, torch.Tensor):
        raise AssertionError("interface_fail: output must be a Tensor")
    if (result.shape != expected.shape or result.dtype != output_dtype or
            result.device != x.device or not result.is_contiguous()):
        raise AssertionError("interface_fail: shape/dtype/device/contiguity")
    if not torch.isfinite(expected).all():
        raise AssertionError("reference_error: non-finite output")
    if not torch.isfinite(result).all():
        raise AssertionError("numeric_fail: non-finite output")
    if any(not torch.equal(t.view(torch.uint8), old.view(torch.uint8)) for t, old in zip(args, before)):
        raise AssertionError("interface_fail: input modified")
    torch.testing.assert_close(result, expected, atol=atol, rtol=rtol,
                               equal_nan=False, check_dtype=True, check_device=True)
    # Convert only for error accounting, after enforcing the actual output dtype.
    error = (result.float() - expected.float()).abs()
    index = int(error.argmax().item())
    cols = expected.shape[1]
    digest = hashlib.sha256()
    component_hashes = []
    for tensor in cpu_args:
        raw = tensor.contiguous().numpy().tobytes()
        digest.update(raw)
        component_hashes.append(hashlib.sha256(raw).hexdigest())
    return {"status": "provisional_pass", "shape": list(x.shape), "output_shape": list(expected.shape),
            "max_abs_error": float(error.max()),
            "over_threshold_count": int((error > atol + rtol * expected.float().abs()).sum()),
            "worst_position": [index // cols, index % cols],
            "expected": float(expected.flatten()[index]), "actual": float(result.flatten()[index]),
            "input_sha256": digest.hexdigest(), "input_component_sha256": component_hashes,
            "input_file": str(input_file) if input_file else None}


def _check_softmax_case(candidate, cpu_x, device, input_file=None):
    return _check_fp32_case(candidate, ref_softmax_f32, (cpu_x,), device, input_file)


def _check_rmsnorm_case(candidate, cpu_args, device, input_file=None):
    return _check_fp32_case(candidate, ref_rmsnorm_f32, cpu_args, device, input_file)


def _rmsnorm_cases():
    for index, shape in enumerate(SHAPES["rmsnorm_f32"], 1):
        for seed in (2026, 2027):
            yield f"R{index:02d}-random-{seed}", seed, _inputs("rmsnorm_f32", shape, seed, "cpu")
    gamma = torch.linspace(.5, 1.5, 33, dtype=torch.float32)
    yield "R02-zero", None, (torch.zeros(3, 33), gamma)
    near = torch.full((3, 33), 1e-4, dtype=torch.float32)
    near.flatten()[1::2] = -1e-4
    yield "R02-near_zero", None, (near, gamma)
    x, gamma = _inputs("rmsnorm_f32", (4, 64), 2026, "cpu")
    yield "R01-gamma_one-2026", 2026, (x, torch.ones_like(gamma))
    yield "R01-gamma_nonuniform-2026", 2026, (x, gamma)


@torch.inference_mode()
def check_rmsnorm_f32(target="exercises", device="cuda", block=256, inputs_dir=None):
    if device != "cuda":
        raise ValueError("rmsnorm_f32 CUDA candidate requires device=cuda")
    settings = configure_cuda_precision()
    module = load_advanced_f32_cuda(target)
    candidate = lambda x, gamma: module.rmsnorm_f32(x, gamma, block)
    records = []
    with torch.autocast(device_type="cuda", enabled=False):
        for case_id, seed, cpu_args in _rmsnorm_cases():
            input_file = None
            if inputs_dir:
                input_file = Path(inputs_dir) / (case_id + ".pt")
                input_file.parent.mkdir(parents=True, exist_ok=True)
                if input_file.exists():
                    saved = torch.load(input_file, map_location="cpu", weights_only=True)
                    if len(saved) != len(cpu_args) or any(not torch.equal(a, b) for a, b in zip(saved, cpu_args)):
                        raise ValueError(f"Saved input differs: {input_file}")
                else:
                    torch.save(cpu_args, input_file)
            record = _check_rmsnorm_case(candidate, cpu_args, device, input_file)
            records.append(dict(record, case_id=case_id, seed=seed))
        # Keep both allocations and the previous output alive across calls.
        x, gamma = _inputs("rmsnorm_f32", (3, 33), 2026, device)
        first = candidate(x, gamma)
        saved_first = first.clone()
        x[:, 0].add_(2.0)
        gamma.mul_(.75)
        second = candidate(x, gamma)
        torch.cuda.synchronize()
        torch.testing.assert_close(second, ref_rmsnorm_f32(x.clone(), gamma.clone()), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(first, saved_first, atol=0, rtol=0)
    source = Path(__file__).resolve().parents[1] / target / "advanced_f32_cuda.cu"
    return {"status": "provisional_pass", "correct": True, "task_id": "OP04",
            "task": "rmsnorm_f32", "numeric_profile": "F32-v1", "spec_version": "weekly-v2.0",
            "tolerance_status": "provisional", "atol": 1e-5, "rtol": 1e-5,
            "target": target, "device": device, "block": block, "cases": len(records),
            "case_results": records, "same_input_address_check": True,
            "output_lifetime_check": True, "precision_settings": settings,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "checker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


@torch.inference_mode()
def check_softmax_f32(target="exercises", device="cuda", block=256, inputs_dir=None):
    if device != "cuda":
        raise ValueError("softmax_f32 CUDA candidate requires device=cuda")
    settings = configure_cuda_precision()
    module = load_advanced_f32_cuda(target)
    candidate = lambda x: module.softmax_f32(x, block)
    records = []
    with torch.autocast(device_type="cuda", enabled=False):
        for case_id, seed, cpu_x in _softmax_cases():
            input_file = None
            if inputs_dir:
                input_file = Path(inputs_dir) / (case_id + ".pt")
                input_file.parent.mkdir(parents=True, exist_ok=True)
                if input_file.exists():
                    saved = torch.load(input_file, map_location="cpu", weights_only=True)
                    if not torch.equal(saved, cpu_x):
                        raise ValueError(f"Saved input differs: {input_file}")
                else:
                    torch.save(cpu_x, input_file)
            record = _check_softmax_case(candidate, cpu_x, device, input_file)
            records.append(dict(record, case_id=case_id, seed=seed))
        # Reuse the SAME input allocation and retain the first output alive.
        x = _inputs("softmax_f32", (3, 33), 2026, device)[0]
        first = candidate(x)
        saved_first = first.clone()
        x[:, 0].add_(2.0)
        second = candidate(x)
        torch.cuda.synchronize()
        torch.testing.assert_close(second, ref_softmax_f32(x.clone()), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(first, saved_first, atol=0, rtol=0)
    source = Path(__file__).resolve().parents[1] / target / "advanced_f32_cuda.cu"
    return {"status": "provisional_pass", "correct": True, "task_id": "OP03",
            "task": "softmax_f32", "numeric_profile": "F32-v1", "spec_version": "weekly-v2.0",
            "tolerance_status": "provisional", "atol": 1e-5, "rtol": 1e-5,
            "target": target, "device": device, "block": block, "cases": len(records),
            "case_results": records, "same_input_address_check": True,
            "output_lifetime_check": True, "precision_settings": settings,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "checker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def _matmul_cases():
    for index, shape in enumerate(MATMUL_SHAPES, 1):
        for seed in (2026, 2027):
            yield f"G{index:02d}-random-{seed}", seed, _inputs("matmul_f32", shape, seed, "cpu")
    yield "H01-hand", None, (torch.tensor([[1., 2., 3.], [4., 5., 6.]]),
                                  torch.tensor([[1., 0.], [0., 1.], [1., 1.]]))
    a, b = _inputs("matmul_f32", MATMUL_SHAPES[1], 2026, "cpu")
    a *= torch.tensor([.01, 1., 100.])[torch.arange(a.shape[1]) % 3][None, :]
    b *= torch.tensor([100., 1., .01])[torch.arange(b.shape[0]) % 3][:, None]
    yield "G02-mixed_magnitude-2026", 2026, (a, b)


def _check_matmul_case(candidate, cpu_args, device, input_file=None):
    return _check_fp32_case(candidate, ref_matmul_f32, cpu_args, device,
                            input_file, atol=1e-4, rtol=1e-4)


@torch.inference_mode()
def check_matmul_f32(task="matmul_f32", target="exercises", device="cuda", block=256, inputs_dir=None):
    if task not in MATMUL_TASKS or device != "cuda":
        raise ValueError("OP06 requires a registered CUDA MatMul variant")
    settings = configure_cuda_precision()
    module = load_advanced_f32_cuda(target)
    candidate = lambda a, b: _call(task, module, (a, b), block)
    records = []
    with torch.autocast(device_type="cuda", enabled=False):
        for case_id, seed, cpu_args in _matmul_cases():
            input_file = None
            if inputs_dir:
                input_file = Path(inputs_dir) / (case_id + ".pt")
                input_file.parent.mkdir(parents=True, exist_ok=True)
                if input_file.exists():
                    saved = torch.load(input_file, map_location="cpu", weights_only=True)
                    if len(saved) != len(cpu_args) or any(not torch.equal(a, b) for a, b in zip(saved, cpu_args)):
                        raise ValueError(f"Saved input differs: {input_file}")
                else:
                    torch.save(cpu_args, input_file)
            record = _check_matmul_case(candidate, cpu_args, device, input_file)
            records.append(dict(record, case_id=case_id, seed=seed))
        a, b = _inputs(task, MATMUL_SHAPES[1], 2026, device)
        first = candidate(a, b)
        saved_first = first.clone()
        a[:, 0].add_(2.)
        b[0, :].add_(.5)
        second = candidate(a, b)
        torch.cuda.synchronize()
        torch.testing.assert_close(second, ref_matmul_f32(a.clone(), b.clone()), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(first, saved_first, atol=0, rtol=0)
    source = Path(__file__).resolve().parents[1] / target / "advanced_f32_cuda.cu"
    return {"status": "provisional_pass", "correct": True, "task_id": "OP06",
            "task": task, "candidate_id": task + "-b" + str(block),
            "numeric_profile": "F32-v1", "spec_version": "weekly-v2.0",
            "tolerance_status": "provisional", "atol": 1e-4, "rtol": 1e-4,
            "target": target, "device": device, "block": block,
            "tile": 16 if task != "matmul_f32" else None,
            "bm": 16 if task != "matmul_f32" else None, "bn": 16 if task != "matmul_f32" else None,
            "bk": MATMUL_BK.get(task, 16 if task == "matmul_f32_tiled" else None), "cases": len(records),
            "load_layout": MATMUL_LAYOUT.get(task),
            "case_results": records, "same_input_address_check": True,
            "output_lifetime_check": True, "precision_settings": settings,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "checker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def _layernorm_cases():
    for shape_id, shape in zip(("R01", "R02", "R04"), SHAPES["layer_norm"]):
        for seed in (2026, 2027):
            yield f"{shape_id}-random-{seed}", seed, _inputs("layer_norm", shape, seed, "cpu")
    yield "R02-constant", None, _special_inputs("layer_norm", "cpu")[0]
    x, gamma, beta = _inputs("layer_norm", (3, 33), 2026, "cpu")
    x = x * torch.tensor([1., .25, 2.])[:, None] + torch.tensor([-8., 0., 8.])[:, None]
    yield "R02-row_difference-2026", 2026, (x, gamma, beta)


def _check_layernorm_case(candidate, cpu_args, device, input_file=None):
    return _check_fp32_case(candidate, ref_layer_norm, cpu_args, device, input_file)


@torch.inference_mode()
def check_layernorm_f32(target="exercises", device="cuda", block=256, inputs_dir=None):
    if device != "cuda":
        raise ValueError("LayerNorm candidate requires device=cuda")
    settings = configure_cuda_precision()
    module = load_advanced_f32_cuda(target)
    candidate = lambda x, gamma, beta: module.layer_norm(x, gamma, beta, block)
    records = []
    with torch.autocast(device_type="cuda", enabled=False):
        for case_id, seed, cpu_args in _layernorm_cases():
            input_file = None
            if inputs_dir:
                input_file = Path(inputs_dir) / (case_id + ".pt")
                input_file.parent.mkdir(parents=True, exist_ok=True)
                if input_file.exists():
                    saved = torch.load(input_file, map_location="cpu", weights_only=True)
                    if (len(saved) != len(cpu_args) or any(
                            a.dtype != b.dtype or a.shape != b.shape or
                            not torch.equal(a.contiguous().view(torch.uint8), b.view(torch.uint8))
                            for a, b in zip(saved, cpu_args))):
                        raise ValueError(f"Saved input differs: {input_file}")
                else:
                    torch.save(cpu_args, input_file)
            record = _check_layernorm_case(candidate, cpu_args, device, input_file)
            records.append(dict(record, case_id=case_id, seed=seed))
        x, gamma, beta = _inputs("layer_norm", (3, 33), 2026, device)
        first = candidate(x, gamma, beta)
        saved_first = first.clone()
        x[:, 0].add_(.5)
        gamma.mul_(.75)
        beta.add_(.125)
        second = candidate(x, gamma, beta)
        torch.cuda.synchronize()
        torch.testing.assert_close(second, ref_layer_norm(x.clone(), gamma.clone(), beta.clone()),
                                   atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(first, saved_first, atol=0, rtol=0)
    source = Path(__file__).resolve().parents[1] / target / "advanced_f32_cuda.cu"
    return {"status": "provisional_pass", "correct": True, "task_id": "OP05",
            "task": "layer_norm", "candidate_id": "layer_norm-baseline-b" + str(block),
            "numeric_profile": "F32-v1", "spec_version": "weekly-v2.0",
            "tolerance_status": "provisional", "atol": 1e-5, "rtol": 1e-5,
            "target": target, "device": device, "block": block, "cases": len(records),
            "case_results": records, "same_input_address_check": True,
            "output_lifetime_check": True, "precision_settings": settings,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "checker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def _mbs_cases():
    for shape_id, shape in zip(("G01", "G02", "G06"), SHAPES["matmul_bias_silu"]):
        for seed in (2026, 2027):
            yield f"{shape_id}-random-{seed}", seed, _inputs("matmul_bias_silu", shape, seed, "cpu")
    a, b, bias = _inputs("matmul_bias_silu", (17, 33, 19), 2026, "cpu")
    yield "G02-zero_bias-2026", 2026, (a.clone(), b.clone(), torch.zeros_like(bias))
    yield "G02-nonzero_bias-2026", 2026, (a.clone(), b.clone(), bias.clone())
    yield "G02-zero_A", None, (torch.zeros_like(a), b.clone(), torch.linspace(-.5, .5, 19).half())
    yield "H01-round_C", None, (torch.tensor([[1., 2.**-6]], dtype=torch.float16),
                                torch.tensor([[1.], [2.**-5]], dtype=torch.float16),
                                torch.tensor([-1.], dtype=torch.float16))
    yield "H02-round_D", None, _special_inputs("matmul_bias_silu", "cpu")[1]


def _check_mbs_case(candidate, cpu_args, device, input_file=None):
    return _check_fp32_case(candidate, ref_matmul_bias_silu, cpu_args, device, input_file,
                            atol=1e-3, rtol=1e-3, output_dtype=torch.float16)


def _check_mbs_stages(stages, cpu_args, device, strict=False):
    if not isinstance(stages, (tuple, list)) or len(stages) != 3:
        raise AssertionError("interface_fail: stages must return C, D, Y")
    reference_args = tuple(t.to(device).clone() for t in cpu_args)
    expected = ref_matmul_bias_silu_stages(*reference_args)
    records = []
    for name, result, reference in zip(("C", "D", "Y"), stages, expected):
        if (not isinstance(result, torch.Tensor) or result.dtype != torch.float16 or
                result.shape != reference.shape or result.device != reference.device or
                not result.is_contiguous()):
            raise AssertionError("interface_fail: stage shape/dtype/device/contiguity")
        if not torch.isfinite(result).all() or not torch.isfinite(reference).all():
            raise AssertionError("numeric_fail: non-finite stage")
        # Only two exactly representable hand probes require exact C/D equality;
        # ordinary dot products still use the registered provisional tolerance.
        atol, rtol = (0., 0.) if strict and name in ("C", "D") else (1e-3, 1e-3)
        torch.testing.assert_close(result, reference, atol=atol, rtol=rtol, equal_nan=False)
        error = (result.float() - reference.float()).abs()
        record = dict(stage=name, max_abs_error=float(error.max()), atol=atol, rtol=rtol,
                      over_threshold_count=int((error > atol + rtol * reference.float().abs()).sum()))
        if strict:
            record.update(actual=result.detach().cpu().tolist(), expected=reference.detach().cpu().tolist())
        records.append(record)
    return dict(status="provisional_pass", strict_C_D_probe=strict, stages=records)


@torch.inference_mode()
def check_matmul_bias_silu(target="exercises", device="cuda", block=256, inputs_dir=None):
    if device != "cuda":
        raise ValueError("OP07 CUDA candidate requires device=cuda")
    settings = configure_cuda_precision()
    module = load_advanced_f32_cuda(target)
    candidate = lambda a, b, bias: module.matmul_bias_silu(a, b, bias, block)
    records, probes = [], []
    with torch.autocast(device_type="cuda", enabled=False):
        for case_id, seed, cpu_args in _mbs_cases():
            input_file = None
            if inputs_dir:
                input_file = Path(inputs_dir) / (case_id + ".pt")
                input_file.parent.mkdir(parents=True, exist_ok=True)
                if input_file.exists():
                    saved = torch.load(input_file, map_location="cpu", weights_only=True)
                    if len(saved) != len(cpu_args) or any(a.dtype != b.dtype or a.shape != b.shape or
                            not torch.equal(a.contiguous().view(torch.uint8), b.view(torch.uint8))
                            for a, b in zip(saved, cpu_args)):
                        raise ValueError(f"Saved input differs: {input_file}")
                else:
                    torch.save(cpu_args, input_file)
            record = _check_mbs_case(candidate, cpu_args, device, input_file)
            args = tuple(t.to(device).clone() for t in cpu_args)
            before = tuple(t.clone() for t in args)
            outputs = module.matmul_bias_silu_stages(*args, block)
            strict = case_id.startswith("H")
            stages = _check_mbs_stages(outputs, cpu_args, device, strict=strict)
            if any(not torch.equal(t.view(torch.uint8), old.view(torch.uint8)) for t, old in zip(args, before)):
                raise AssertionError("interface_fail: stage call modified an input")
            records.append(dict(record, case_id=case_id, seed=seed, stage_validation=stages))
            if strict:
                probes.append(dict(case_id=case_id, **stages))
        args = _inputs("matmul_bias_silu", (17, 33, 19), 2026, device)
        first = module.matmul_bias_silu_stages(*args, block)
        saved_first = tuple(t.clone() for t in first)
        args[0][:, 0].add_(.125)
        args[1][0, :].mul_(.5)
        args[2].add_(.0625)
        second = module.matmul_bias_silu_stages(*args, block)
        _check_mbs_stages(second, tuple(t.cpu() for t in args), device)
        torch.testing.assert_close(candidate(*args), ref_matmul_bias_silu(*args), atol=1e-3, rtol=1e-3)
        for actual, saved in zip(first, saved_first):
            torch.testing.assert_close(actual, saved, atol=0, rtol=0)
        torch.cuda.synchronize()
    source = Path(__file__).resolve().parents[1] / target / "advanced_f32_cuda.cu"
    return dict(status="provisional_pass", correct=True, task_id="OP07", task="matmul_bias_silu",
        candidate_id="matmul_bias_silu-baseline-b" + str(block), numeric_profile="F16-RND-v1",
        spec_version="weekly-v2.0", tolerance_status="provisional", atol=1e-3, rtol=1e-3,
        target=target, device=device, block=block, cases=len(records), case_results=records,
        rounding_probe_results=probes, same_input_address_check=True, output_lifetime_check=True,
        precision_settings=settings, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def _rrn_cases():
    for shape_id, shape in zip(("R01", "R02", "R06"), SHAPES["residual_rms_norm"]):
        for seed in (2026, 2027):
            yield f"{shape_id}-random-{seed}", seed, _inputs("residual_rms_norm", shape, seed, "cpu")
    x, residual, gamma = _inputs("residual_rms_norm", (3, 33), 2026, "cpu")
    yield "R02-zero_residual-2026", 2026, (x.clone(), torch.zeros_like(residual), gamma.clone())
    yield "R02-nonzero_residual-2026", 2026, (x.clone(), residual.clone(), gamma.clone())
    yield "R02-both_zero", None, (torch.zeros_like(x), torch.zeros_like(residual), gamma.clone())
    near = torch.full_like(x, 1e-4)
    near.flatten()[1::2] = -1e-4
    yield "R02-near_zero", None, (near, torch.zeros_like(residual), gamma.clone())
    yield "H01-round_U", None, _special_inputs("residual_rms_norm", "cpu")[1]


def _check_rrn_case(candidate, cpu_args, device, input_file=None):
    return _check_fp32_case(candidate, ref_residual_rms_norm, cpu_args, device, input_file,
                            atol=1e-3, rtol=1e-3, output_dtype=torch.float16)


def _check_rrn_stages(stages, cpu_args, device, strict=False):
    if not isinstance(stages, (tuple, list)) or len(stages) != 2:
        raise AssertionError("interface_fail: stages must return U, Y")
    reference_args = tuple(t.to(device).clone() for t in cpu_args)
    expected = ref_residual_rms_norm_stages(*reference_args)
    records = []
    for name, result, reference in zip(("U", "Y"), stages, expected):
        if (not isinstance(result, torch.Tensor) or result.dtype != torch.float16 or
                result.shape != reference.shape or result.device != reference.device or not result.is_contiguous()):
            raise AssertionError("interface_fail: stage shape/dtype/device/contiguity")
        if not torch.isfinite(result).all() or not torch.isfinite(reference).all():
            raise AssertionError("numeric_fail: non-finite stage")
        atol, rtol = (0., 0.) if strict and name == "U" else (1e-3, 1e-3)
        torch.testing.assert_close(result, reference, atol=atol, rtol=rtol, equal_nan=False)
        error = (result.float() - reference.float()).abs()
        record = dict(stage=name, max_abs_error=float(error.max()), atol=atol, rtol=rtol,
                      over_threshold_count=int((error > atol + rtol * reference.float().abs()).sum()))
        if strict:
            record.update(actual=result.detach().cpu().tolist(), expected=reference.detach().cpu().tolist())
        records.append(record)
    return dict(status="provisional_pass", strict_U_probe=strict, stages=records)


@torch.inference_mode()
def check_residual_rms_norm(target="exercises", device="cuda", block=256, inputs_dir=None):
    if device != "cuda":
        raise ValueError("OP08 CUDA candidate requires device=cuda")
    settings = configure_cuda_precision()
    module = load_advanced_f32_cuda(target)
    candidate = lambda x, residual, gamma: module.residual_rms_norm(x, residual, gamma, block)
    records, probes = [], []
    with torch.autocast(device_type="cuda", enabled=False):
        for case_id, seed, cpu_args in _rrn_cases():
            input_file = None
            if inputs_dir:
                input_file = Path(inputs_dir) / (case_id + ".pt")
                input_file.parent.mkdir(parents=True, exist_ok=True)
                if input_file.exists():
                    saved = torch.load(input_file, map_location="cpu", weights_only=True)
                    if len(saved) != len(cpu_args) or any(a.dtype != b.dtype or a.shape != b.shape or
                            not torch.equal(a.contiguous().view(torch.uint8), b.view(torch.uint8))
                            for a, b in zip(saved, cpu_args)):
                        raise ValueError(f"Saved input differs: {input_file}")
                else:
                    torch.save(cpu_args, input_file)
            record = _check_rrn_case(candidate, cpu_args, device, input_file)
            args = tuple(t.to(device).clone() for t in cpu_args)
            before = tuple(t.clone() for t in args)
            outputs = module.residual_rms_norm_stages(*args, block)
            strict = case_id.startswith("H")
            stages = _check_rrn_stages(outputs, cpu_args, device, strict=strict)
            if any(not torch.equal(t.view(torch.uint8), old.view(torch.uint8)) for t, old in zip(args, before)):
                raise AssertionError("interface_fail: stage call modified an input")
            records.append(dict(record, case_id=case_id, seed=seed, stage_validation=stages))
            if strict:
                probes.append(dict(case_id=case_id, **stages))
        args = _inputs("residual_rms_norm", (3, 33), 2026, device)
        first = module.residual_rms_norm_stages(*args, block)
        saved_first = tuple(t.clone() for t in first)
        args[0][:, 0].add_(.125)
        args[1][:, 1].sub_(.125)
        args[2].mul_(.75)
        second = module.residual_rms_norm_stages(*args, block)
        _check_rrn_stages(second, tuple(t.cpu() for t in args), device)
        torch.testing.assert_close(candidate(*args), ref_residual_rms_norm(*args), atol=1e-3, rtol=1e-3)
        for actual, saved in zip(first, saved_first):
            torch.testing.assert_close(actual, saved, atol=0, rtol=0)
        torch.cuda.synchronize()
    source = Path(__file__).resolve().parents[1] / target / "advanced_f32_cuda.cu"
    return dict(status="provisional_pass", correct=True, task_id="OP08", task="residual_rms_norm",
        candidate_id="residual_rms_norm-baseline-b" + str(block), numeric_profile="F16-RND-v1",
        spec_version="weekly-v2.0", tolerance_status="provisional", atol=1e-3, rtol=1e-3,
        target=target, device=device, block=block, cases=len(records), case_results=records,
        rounding_probe_results=probes, same_input_address_check=True, output_lifetime_check=True,
        precision_settings=settings, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def check_f32(target="exercises", device="cuda", task="layer_norm", block=256, inputs_dir=None):
    if task == "residual_rms_norm":
        return check_residual_rms_norm(target, device, block, inputs_dir)
    if task == "matmul_bias_silu":
        return check_matmul_bias_silu(target, device, block, inputs_dir)
    if task == "layer_norm":
        return check_layernorm_f32(target, device, block, inputs_dir)
    if task in MATMUL_TASKS:
        return check_matmul_f32(task, target, device, block, inputs_dir)
    if task == "rmsnorm_f32":
        return check_rmsnorm_f32(target, device, block, inputs_dir)
    if task == "softmax_f32":
        return check_softmax_f32(target, device, block, inputs_dir)
    raise ValueError(f"Unknown F32/F16-RND task: {task}")
