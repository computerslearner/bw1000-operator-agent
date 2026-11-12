"""Correctness checks independent of candidate claims."""
import torch


class CorrectnessError(ValueError):
    def __init__(self, reason, **details):
        self.reason = reason
        self.details = details
        super().__init__(reason)


def check_result(a, b, old_a, old_b, y, expected, *, rtol, atol):
    if not isinstance(y, torch.Tensor):
        raise CorrectnessError("output_type")
    if y.shape != expected.shape:
        raise CorrectnessError("shape", actual=list(y.shape), expected=list(expected.shape))
    if y.dtype != expected.dtype:
        raise CorrectnessError("dtype", actual=str(y.dtype), expected=str(expected.dtype))
    if y.device != expected.device:
        raise CorrectnessError("device", actual=str(y.device), expected=str(expected.device))
    if not torch.equal(a, old_a) or not torch.equal(b, old_b):
        raise CorrectnessError("input_modified")
    if not bool(torch.isfinite(expected).all()):
        raise CorrectnessError("reference_nonfinite")
    finite = torch.isfinite(y)
    if not bool(finite.all()):
        first = int((~finite).nonzero()[0].item())
        raise CorrectnessError("nonfinite_output", first_bad_index=first)
    delta = (y - expected).abs()
    max_abs = float(delta.max().item())
    nonzero = expected != 0
    max_relative = (float((delta[nonzero] / expected[nonzero].abs()).max().item())
                    if bool(nonzero.any()) else 0.0)
    close = torch.isclose(y, expected, rtol=rtol, atol=atol, equal_nan=False)
    if not bool(close.all()):
        first = int((~close).nonzero()[0].item())
        raise CorrectnessError("numerical", first_bad_index=first,
                               actual=float(y[first].item()),
                               expected=float(expected[first].item()),
                               max_abs_error=max_abs)
    return {"status": "passed", "max_abs_error": max_abs,
            "max_relative_error_on_nonzero_reference": max_relative}


def run_cases(kernels, rows, policy, *, device="cuda", synchronize=None):
    from tasks.add_relu_fp32_v1.reference import make_inputs, reference, validate_inputs
    synchronize = synchronize or torch.cuda.synchronize
    results = []
    with torch.inference_mode():
        for case in rows:
            a, b = make_inputs(case["N"], case["seed"], device=device,
                               pattern=case["pattern"])
            validate_inputs(a, b)
            old_a, old_b = a.clone(), b.clone()
            expected = reference(old_a, old_b)
            y = torch.full_like(a, float("nan"))
            kernels[case["N"]](a, b, y)
            synchronize()
            try:
                result = check_result(a, b, old_a, old_b, y, expected,
                                      rtol=policy["rtol"], atol=policy["atol"])
            except CorrectnessError as exc:
                result = {"status": "failed", "reason": exc.reason, **exc.details}
            results.append({**case, **result})
    return results
