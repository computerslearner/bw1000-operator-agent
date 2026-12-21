"""Create a fresh software-test checkout with locally derived public projection bindings.

No deployment, old receipt, results reference or source configuration is modified.
Run from a clean Linux source checkout and point pytest at the resulting directory.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from runner.contract import ROOT

ORIGIN = "/srv/shaowenjie-storage/hlk/"
PUBLIC = {"tasks/matmul_bias_silu_v1/reference.py"} | {
    "configs/matmul_bias_silu_" + name + ".json"
    for name in (
        "measured_width_dispatch_v1",
        "public_order_witness_v1",
        "public_tail_v1",
        "width_checks_v1",
        "width_checks_v2",
        "width_checks_v3",
    )
}
TAIL = "configs/matmul_bias_silu_public_tail_v1.json"
FOLDERS = (
    "agent",
    "analysis",
    "optimization",
    "runner",
    "configs",
    "kernels",
    "tasks",
    "tests",
    "scripts",
    "schemas",
    "env",
    "docs",
    ".agents/skills",
    "results/engineering/operator_skills/v6_evaluation01",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def derive(value, source, target):
    if isinstance(value, list):
        return [derive(v, source, target) for v in value]
    if not isinstance(value, dict):
        return value
    path = value.get("path")
    if isinstance(path, str) and path.startswith(ORIGIN) and path[len(ORIGIN) :] in PUBLIC:
        relative = path[len(ORIGIN) :]
        if set(value) != {"path", "sha256"} or value["sha256"] != digest(source / relative):
            raise ValueError("changed original binding: " + relative)
        return {"path": str(target / relative), "sha256": digest(target / relative)}
    result = {k: derive(v, source, target) for k, v in value.items()}
    if "tail_sha256" in value:
        if value["tail_sha256"] != digest(source / TAIL):
            raise ValueError("changed original tail digest")
        result["tail_sha256"] = digest(target / TAIL)
    return result


def prepare(source, target):
    source, target = source.resolve(), target.resolve()
    if any(target.is_relative_to(source / f) for f in FOLDERS):
        raise ValueError("destination overlaps the source inventory")
    target.mkdir(exist_ok=False)
    (target / "temp").mkdir()
    for folder in FOLDERS:
        src = source / folder
        if src.is_symlink() or any(x.is_symlink() for x in src.rglob("*")):
            raise ValueError("unexpected source symlink: " + folder)
        shutil.copytree(
            src, target / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
        )
    changes = {}
    parents = sorted((source / "configs").glob("source_generation*projection*.json"))
    # The task reference is the leaf. Derive the four dependent files before the policies.
    for path in [source / r for r in sorted(PUBLIC) if r.endswith(".json")] + parents:
        relative = path.relative_to(source)
        dst = target / relative
        original = json.loads(path.read_bytes())
        revised = derive(original, source, target)
        if original != revised:
            dst.write_text(json.dumps(revised, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
            changes[str(relative)] = {"before": digest(path), "after": digest(dst)}
    for relative, state in changes.items():
        path = source / relative
        if digest(path) != state["before"] or derive(
            json.loads(path.read_bytes()), source, target
        ) != json.loads((target / relative).read_bytes()):
            raise ValueError("binding verification failed")
    manifest = {
        "scope": "software regression only",
        "source": str(source),
        "target": str(target),
        "changes": changes,
    }
    (target / "projection-bindings.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf8"
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    manifest = prepare(ROOT, parser.parse_args().target)
    print("verified", len(manifest["changes"]), "derived files")
