"""weekly-v2.0 OP02/F32-v1: two-dimensional last-axis sum, keepdim=True."""
import torch


def validate_inputs(x):
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or min(x.shape) <= 0:
        raise ValueError("OP02 requires a nonempty two-dimensional tensor")
    if x.dtype != torch.float32 or not x.is_contiguous():
        raise ValueError("OP02/F32-v1 requires contiguous float32")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("inputs must be finite")


def reference(x):
    return torch.sum(x, dim=-1, keepdim=True, dtype=torch.float32)


def make_inputs(case):
    m,n,pattern=case["M"],case["N"],case["pattern"]
    if pattern == "uniform":
        generator=torch.Generator(device="cpu").manual_seed(case["seed"])
        x=torch.rand((m,n),generator=generator,dtype=torch.float32)*2-1
    elif pattern == "tail_spike":
        x=torch.zeros((m,n),dtype=torch.float32)
        x[:,-1]=1
    elif pattern == "cancellation":
        row=torch.tensor([10000.,1.,-10000.,1.]).repeat((n+3)//4)[:n]
        x=row.repeat(m,1).contiguous()
    elif pattern == "ones":
        x=torch.ones((m,n),dtype=torch.float32)
    else:
        raise ValueError("unknown OP02 input pattern")
    validate_inputs(x)
    return (x,)
