"""Multi-generation evolutionary kernel archive for autonomous HIP source synthesis.

Maintains verified parent/child kernel nodes, tracks best champion per target,
records falsified hypotheses so later generations never repeat dead ends, and
produces a compact (<800 B) digest for the LLM planner.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class EvolutionArchive:
    """Persistent elite archive for multi-generation GPU kernel source evolution."""

    def __init__(self, archive_path: Path) -> None:
        self.archive_path = Path(archive_path)
        self.nodes: dict[str, dict[str, Any]] = {}
        self.falsified_routes: list[dict[str, Any]] = []
        self.champion_id: str | None = None
        if self.archive_path.is_file():
            self._load()

    def _load(self) -> None:
        data = json.loads(self.archive_path.read_text(encoding="utf-8"))
        self.nodes = data.get("nodes") or {}
        self.falsified_routes = data.get("falsified_routes") or []
        self.champion_id = data.get("champion_id")

    def save(self) -> None:
        self.archive_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "champion_id": self.champion_id,
            "nodes": self.nodes,
            "falsified_routes": self.falsified_routes,
        }
        tmp = self.archive_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.archive_path)

    def register_node(
        self,
        *,
        node_id: str,
        parent_id: str | None,
        hip_path: str,
        wall_us: float,
        achieved_tflops: float,
        speedup_vs_base: float,
        algorithm_family: str,
        summary: str,
        isa_summary: dict[str, Any] | None = None,
        pmc_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        gen = 0 if parent_id is None else int(self.nodes.get(parent_id, {}).get("generation", 0)) + 1
        node = {
            "node_id": node_id,
            "parent_id": parent_id,
            "generation": gen,
            "hip_path": hip_path,
            "wall_us": round(float(wall_us), 3),
            "achieved_tflops": round(float(achieved_tflops), 2),
            "speedup_vs_base": round(float(speedup_vs_base), 4),
            "algorithm_family": algorithm_family,
            "summary": summary[:240],
            "isa_registers": (isa_summary or {}).get("registers"),
            "isa_flags": (isa_summary or {}).get("isa_flags", []),
            "pmc_core": pmc_summary,
        }
        self.nodes[node_id] = node
        if self.champion_id is None or node["wall_us"] < self.nodes[self.champion_id]["wall_us"]:
            self.champion_id = node_id
        self.save()
        return node

    def record_falsified(
        self,
        *,
        attempt_id: str,
        parent_id: str | None,
        algorithm_family: str,
        hypothesis: str,
        outcome: str,
        wall_us: float | None = None,
    ) -> None:
        self.falsified_routes.append(
            {
                "attempt_id": attempt_id,
                "parent_id": parent_id,
                "algorithm_family": algorithm_family,
                "hypothesis": hypothesis[:160],
                "outcome": outcome[:160],
                "wall_us": round(float(wall_us), 3) if wall_us is not None else None,
            }
        )
        self.save()

    def get_champion(self) -> dict[str, Any] | None:
        if self.champion_id and self.champion_id in self.nodes:
            return self.nodes[self.champion_id]
        return None

    def get_compact_digest(self, top_k: int = 4) -> dict[str, Any]:
        """Return a compact (<800 B) archive summary for the LLM planner."""
        ranked = sorted(self.nodes.values(), key=lambda n: n["wall_us"])
        elites = [
            {
                "node_id": n["node_id"],
                "parent_id": n["parent_id"],
                "gen": n["generation"],
                "wall_us": n["wall_us"],
                "tflops": n["achieved_tflops"],
                "vs_base": n["speedup_vs_base"],
                "algo": n["algorithm_family"],
                "vgpr": (n.get("isa_registers") or {}).get("vgpr"),
                "scratch": (n.get("isa_registers") or {}).get("scratch_bytes"),
                "flags": n.get("isa_flags", [])[:2],
            }
            for n in ranked[:top_k]
        ]
        return {
            "champion_id": self.champion_id,
            "total_verified_nodes": len(self.nodes),
            "elites": elites,
            "recent_falsified": self.falsified_routes[-4:],
        }
