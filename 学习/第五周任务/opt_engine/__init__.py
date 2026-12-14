"""Shared BW1000 (gfx936) operator optimization engine.

Provides:
- bottleneck_analyzer: Hardware-grounded bottleneck classifier from hipprof + audit + timing.
- aa_guard: Anti-noise same-card A/A stability gate with automatic retry & hard abort.
- hip_direct_backend: Native HIP C++ zero-wrapper compiler & verified kernel templates.
"""
from .aa_guard import AAUnsafeError, run_aa_with_stability_gate
from .bottleneck_analyzer import analyze_kernel_bottleneck

__all__ = [
    "AAUnsafeError",
    "analyze_kernel_bottleneck",
    "run_aa_with_stability_gate",
]
