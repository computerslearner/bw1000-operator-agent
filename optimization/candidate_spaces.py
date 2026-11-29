"""Candidate spaces preserve plan order and materialize reviewed source snapshots."""
import difflib
import itertools
from dataclasses import dataclass
from typing import Callable, Iterable

from optimization.plans import CandidatePlan

FUSION_STRATEGIES = {
    "residual_rmsnorm_v1": ("retain", "recompute", "writeback"),
    "matmul_bias_silu_v1": ("full", "partial", "separate"),
}


def residual_plans():
    for strategy in FUSION_STRATEGIES["residual_rmsnorm_v1"]:
        for threads in (64, 128, 256):
            blocks = (128, 256, 512, 1024) if strategy == "writeback" else (256,)
            for block in blocks:
                yield {"strategy":strategy, "threads":threads, "block":block, "tile":None}


def matmul_plans():
    for strategy, threads, tm, tn, tk in itertools.product(
            FUSION_STRATEGIES["matmul_bias_silu_v1"], (64,128,256), (16,32), (16,32), (8,16,32)):
        yield {"strategy":strategy, "threads":threads, "block":256, "tile":[tm,tn,tk]}


def empty_plans():
    return ()


@dataclass(frozen=True)
class CandidateSpace:
    name: str
    version: int
    plans: Callable[[], Iterable[dict]]
    default_strategy: str | None = None

    def __call__(self, task_key):
        if not isinstance(task_key, str) or not task_key:
            raise ValueError("task key must be non-empty")
        return tuple(CandidatePlan.from_dict(p).to_dict() for p in self.plans())

    def materialize(self, store, task_key, parent, plan):
        CandidatePlan.from_dict(plan)
        if plan not in self(task_key):
            raise ValueError("plan does not belong to the candidate space")
        entry = parent.manifest["entry"]
        source = parent.files[entry].decode()
        revised = source
        if self.default_strategy is not None and plan["strategy"] != self.default_strategy:
            before = f'STRATEGY = "{self.default_strategy}"'
            if revised.count(before) != 1:
                raise ValueError("candidate strategy template changed")
            revised = revised.replace(before, f'STRATEGY = "{plan["strategy"]}"', 1)
        if plan["tile"]:
            for axis, value in zip("mnk", plan["tile"]):
                before = f"    tile_{axis} = 16\n"
                if revised.count(before) != 1:
                    raise ValueError("candidate tile template changed")
                revised = revised.replace(before, f"    tile_{axis} = {value}\n", 1)
        if revised == source:
            return parent
        patch = "".join(difflib.unified_diff(
            source.splitlines(keepends=True), revised.splitlines(keepends=True),
            fromfile=f"a/{entry}", tofile=f"b/{entry}")).encode()
        return store.apply(task_key, parent.id, patch)


residual = CandidateSpace("residual-storage", 1, residual_plans, "retain")
matmul = CandidateSpace("matmul-epilogue", 1, matmul_plans, "full")
empty_space = CandidateSpace("source-only", 1, empty_plans)


def configurations(task):
    from optimization.registry import resolve_task_component
    provider = resolve_task_component(task, "candidate_space")
    if provider is None:
        raise ValueError("task has no candidate space")
    return provider(task)


def empty(task):
    return empty_space(task)
