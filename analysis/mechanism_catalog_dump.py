"""Write the read-only, evidence-hashed mechanism catalog for registered shapes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.mechanism_catalog import catalog_for, validate_catalog_record


TARGETS = [
    ("layernorm_compat_v1", "L02", [2048, 4096]),
    ("matmul_v1", "L02", [1024, 1024, 1024]),
    ("reduce_sum_v1", "L01", [512, 4096]),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = [catalog_for(*target) for target in TARGETS]
    for record in records:
        validate_catalog_record(record)
    result = {"schema_version": "mechanism-catalog-batch-v1", "records": records,
              "performance_claims": False, "synthetic": False}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
