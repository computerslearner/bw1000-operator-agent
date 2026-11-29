"""Candidate space and logical features for the SiLU extension."""
import math
from optimization.candidate_spaces import CandidateSpace


def plans():
    for block in (128, 256):
        for threads in (128, 256):
            yield {"strategy":"direct", "block":block, "threads":threads, "tile":None}


space = CandidateSpace("silu-elementwise", 1, plans)


def features(task, shape, plan):
    if task != "silu_fp16_dev_v1" or plan["strategy"] != "direct" or plan["tile"] is not None or len(shape) != 1:
        raise ValueError("unsupported SiLU feature input")
    n = shape[0]
    return {
        "scope":"source_logical_estimate", "read_write_bytes":n * 4,
        "kernel_launches":1, "padded_elements":math.ceil(n / plan["block"]) * plan["block"] - n, "peak_bytes":{}, "buffers":[],
        "unknown":["hardware DRAM transactions","register allocation","occupancy"],
    }
