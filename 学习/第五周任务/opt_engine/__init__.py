"""Shared BW1000 (gfx936) operator optimization engine.

Provides:
- gfx936_microarch: Compact verified gfx936 microarchitecture card (80 CU, wave64, VGPR/SGPR, no AGPR).
- isa_analyzer: Static gfx936 assembly analyzer (`hipcc -S`) extracting 8 core instruction metrics.
- pmc_collector: Compact triple-PMC (`--pmc`, `--pmc-read`, `--pmc-write`) collector with noise filtering.
- bottleneck_analyzer: Hardware-grounded bottleneck classifier & parent-vs-candidate diff card.
- aa_guard: Anti-noise same-card A/A stability gate with automatic retry & hard abort.
- hip_direct_backend: Native HIP C++ zero-wrapper compiler & verified kernel templates.
"""
from .aa_guard import AAUnsafeError, run_aa_with_stability_gate
from .bottleneck_analyzer import analyze_kernel_bottleneck, diff_parent_vs_candidate
from .gfx936_microarch import GFX936_MICROARCH, estimate_sgpr_max_waves_per_cu, get_compact_microarch_card
from .isa_analyzer import analyze_gfx936_assembly, compile_and_analyze_hip_isa
from .pmc_collector import build_compact_pmc_view, collect_triple_pmc

__all__ = [
    "AAUnsafeError",
    "GFX936_MICROARCH",
    "analyze_gfx936_assembly",
    "analyze_kernel_bottleneck",
    "build_compact_pmc_view",
    "collect_triple_pmc",
    "compile_and_analyze_hip_isa",
    "diff_parent_vs_candidate",
    "estimate_sgpr_max_waves_per_cu",
    "get_compact_microarch_card",
    "run_aa_with_stability_gate",
]
