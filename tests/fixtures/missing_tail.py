"""Deliberate missing-tail fixture, never an optimization candidate."""
from kernels.add_relu_fp32 import build as correct_build


def build(n, *, block=256, threads=128):
    covered = (n // block) * block
    if covered <= 0:
        raise ValueError("fixture requires at least one complete block")
    compiled = correct_build(covered, block=block, threads=threads)

    def call(a, b, y):
        compiled(a[:covered], b[:covered], y[:covered])

    call.get_kernel_source = compiled.get_kernel_source
    return call
