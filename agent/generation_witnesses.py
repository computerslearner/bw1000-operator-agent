"""Private numerical cases used only by the independent evaluator."""
import torch

CASES = {
    "add_relu_fp16_v1": ["relu-midpoint-tail"],
    "reduce_sum_v1": ["cross-block-signed-tail"],
    "softmax_v1": ["shift-low", "shift-high"],
    "rmsnorm_v1": ["almost-constant-tail"],
    "layernorm_compat_v1": ["centered-tail"],
    "matmul_v1": ["cancel-final-k"],
    "matmul_bias_silu_v1": ["round-product", "round-bias"],
    "residual_rmsnorm_v1": ["round-numerator", "round-statistic"],
    "swiglu_fp16_v1": ["gate-order-tail"],
}
EXACT = {"round-product", "round-bias", "round-numerator", "round-statistic"}


def make(task, shape, name):
    if name not in CASES[task]:
        raise ValueError("unknown independent numerical case")
    m = shape[0]
    dtype = torch.float16
    if name == "relu-midpoint-tail":
        vals = torch.tensor([1., -1., 0.5, 0.50048828125, -0.5, 0.], dtype=dtype)
        adds = torch.tensor([-1., 1., 2**-12, 2**-12, 2**-13, 1.], dtype=dtype)
        idx = torch.arange(m) % len(vals)
        a, b = vals[idx], adds[idx]
        a[-1], b[-1] = 1., 2**-11
        return a, b
    n = shape[1]
    x = torch.zeros((m,n), dtype=dtype)
    if name == "cross-block-signed-tail":
        x[:,0], x[:,128], x[:,-1] = -0.5, 0.125, 0.75
        x[::2,128] = -0.125
        return (x,)
    if name.startswith("shift-"):
        x[:,::3], x[::2,-1] = 0.5, -0.25
        x.add_(-0.75 if name == "shift-low" else 0.5)
        return (x,)
    if name == "almost-constant-tail":
        x.fill_(2**-9)
        x[:,-1] = 2**-6
        gamma = torch.ones(n, dtype=dtype)
        gamma[::2] = -0.5
        return x, gamma
    if name == "centered-tail":
        x.fill_(0.93798828125)
        x[:,-1] -= 0.03125
        return x, torch.ones(n,dtype=dtype), torch.zeros(n,dtype=dtype)
    if name.startswith("round-") and task == "residual_rmsnorm_v1":
        x.fill_(0.5)
        numerator = name == "round-numerator"
        res = torch.full_like(x, 0. if numerator else 2**-12)
        res[:,0] = 2**-12 if numerator else 0.
        return x, res, torch.full((n,), 0.75 if numerator else 1., dtype=dtype)
    if name == "gate-order-tail":
        x.fill_(-2.)
        x[::2,::3] = 0.5
        up = torch.full_like(x, 3.)
        up[:,-1] = -4.
        return x, up
    k = shape[2]
    a, b = torch.zeros((m,k),dtype=dtype), torch.zeros((k,n),dtype=dtype)
    if name == "cancel-final-k":
        a[:,0], a[:,1], a[:,-1] = 1., -1., 0.5
        b[0,:], b[1,:], b[-1,:] = 0.75, 0.75, 0.5
        b[-1,::2] = -0.25
        return a, b
    from optimization.rounding_audit import WITNESSES
    left, right, offset, _, _ = WITNESSES[name.removeprefix("round-")]
    a[0,-1], b[-1,0] = left, right
    bias = torch.zeros(n, dtype=dtype)
    bias[0] = offset
    return a, b, bias
