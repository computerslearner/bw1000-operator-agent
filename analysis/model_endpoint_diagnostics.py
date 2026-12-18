"""Run endpoint diagnostics from config and immutable retry-01 states only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from agent.generation import read
from agent.model_endpoint_diagnostics import diagnostics, generation_recovery_gate


def run(config: Path, request_states: dict[str, Path], out: Path,
        health_evidence: Path | None = None, generation_evidence: Path | None = None):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "diagnostics.json").exists():
        raise FileExistsError(f"refusing to replace existing diagnostics: {out / 'diagnostics.json'}")
    config_bytes = config.read_bytes()
    config_value = read(config)
    states = {name: read(path) for name, path in request_states.items()}
    result = diagnostics(config_value, states)
    health = read(health_evidence) if health_evidence and health_evidence.exists() else None
    generation = read(generation_evidence) if generation_evidence and generation_evidence.exists() else None
    result["recovery_gate"] = generation_recovery_gate(health=health, generation=generation)
    result["input_files"] = {
        "config": {"path": str(config), "sha256": hashlib.sha256(config_bytes).hexdigest()},
        "request_states": {
            name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for name, path in request_states.items()
        },
    }
    result["formal_repair_allowed"] = False
    (out / "diagnostics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", type=Path, required=True); p.add_argument("--layernorm-state", type=Path, required=True); p.add_argument("--matmul-state", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--health-evidence", type=Path)
    p.add_argument("--generation-evidence", type=Path)
    args = p.parse_args(); run(args.config.resolve(), {"layernorm": args.layernorm_state.resolve(), "matmul": args.matmul_state.resolve()}, args.out.resolve(), args.health_evidence.resolve() if args.health_evidence else None, args.generation_evidence.resolve() if args.generation_evidence else None)


if __name__ == "__main__": main()
