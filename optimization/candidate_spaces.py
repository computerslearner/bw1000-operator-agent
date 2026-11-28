"""Versioned candidate-space providers used by optimization adapters."""
import itertools

FUSION_STRATEGIES = {
    "residual_rmsnorm_v1": ("retain", "recompute", "writeback"),
    "matmul_bias_silu_v1": ("full", "partial", "separate"),
}


def configurations(task):
    if task == "residual_rmsnorm_v1":
        for strategy in FUSION_STRATEGIES[task]:
            for threads in (64, 128, 256):
                blocks = (128, 256, 512, 1024) if strategy == "writeback" else (256,)
                for block in blocks:
                    yield {"strategy": strategy, "threads": threads, "block": block, "tile": None}
        return
    if task == "matmul_bias_silu_v1":
        for strategy, threads, tile_m, tile_n, tile_k in itertools.product(
                FUSION_STRATEGIES[task], (64, 128, 256), (16, 32), (16, 32), (8, 16, 32)):
            yield {"strategy": strategy, "threads": threads, "block": 256,
                   "tile": [tile_m, tile_n, tile_k]}
        return
    raise ValueError("no registered template candidate space for " + task)


def empty(task):
    """Return an explicit empty space for tasks without a template provider."""
    if not isinstance(task, str) or not task:
        raise ValueError("task key must be non-empty")
    return ()
