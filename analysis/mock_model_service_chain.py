"""Write the completely offline mock generation chain evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.mock_model_service import fixture, run_all


def run(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    result = run_all()
    (out / "mock-summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name in ["layernorm_valid", "matmul_valid", "http_500", "bad_schema", "threads_only", "semantic_change", "duplicate_schedule"]:
        status, raw = fixture(name)
        (out / (name + ".fixture.json")).write_bytes(raw)
        (out / (name + ".status.json")).write_text(json.dumps(result["results"][name], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", type=Path, required=True); args = p.parse_args(); run(args.out.resolve())


if __name__ == "__main__": main()
