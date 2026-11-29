"""Portable plan and source identity for optimization candidates."""
from dataclasses import dataclass
import re

from runner.contract import positive_integer

PLAN_FIELDS = {"strategy", "threads", "block", "tile"}


@dataclass(frozen=True)
class CandidatePlan:
    strategy: str
    threads: int
    block: int
    tile: tuple | None = None

    def __post_init__(self):
        if not isinstance(self.strategy, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", self.strategy):
            raise ValueError("invalid candidate strategy")
        for name, limit in (("threads",1024), ("block",65536)):
            positive_integer(getattr(self, name), name)
            if getattr(self,name) > limit:
                raise ValueError("candidate plan exceeds the runner limits")
        if self.tile is not None:
            if not isinstance(self.tile, tuple) or len(self.tile) != 3:
                raise ValueError("candidate tile must contain three dimensions")
            for size in self.tile:
                positive_integer(size, "tile dimension")

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) != PLAN_FIELDS:
            raise ValueError("missing or unknown candidate plan fields")
        tile = value["tile"]
        if tile is not None and not isinstance(tile, (list, tuple)):
            raise ValueError("candidate tile must be a sequence")
        return cls(value["strategy"], value["threads"], value["block"],
                   None if tile is None else tuple(tile))

    def to_dict(self):
        return {"strategy":self.strategy, "threads":self.threads, "block":self.block,
                "tile":None if self.tile is None else list(self.tile)}


def source_ir(candidate, plan, space):
    from runner.task_registry import get_task_adapter
    adapter = get_task_adapter(candidate.manifest["task_key"])
    contract = adapter.contract_descriptor()
    if candidate.manifest["task_hash"] != contract["task_hash"]:
        raise ValueError("candidate IR belongs to a different numerical contract")
    return {
        "schema_version":1, "task_key":adapter.key, "task_hash":contract["task_hash"],
        "numeric_profile":adapter.metadata.get("numeric_profile"),
        "spec_version":adapter.metadata.get("spec_version"),
        "space":{"name":space.name, "version":space.version},
        "plan":CandidatePlan.from_dict(plan).to_dict(),
        "source":{"candidate_id":candidate.id, "manifest_sha256":candidate.manifest_sha256,
                  "parent_id":candidate.manifest["parent_id"], "entry":candidate.manifest["entry"],
                  "files":dict(candidate.manifest["files"])},
    }
