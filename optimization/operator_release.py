"""Inspect the frozen BW1000 engineering release or verify its source and evidence hashes."""
import argparse
import hashlib
import json
from pathlib import Path

from runner.contract import ROOT


RELEASES = ROOT / "results/engineering/operator_skills"
MANIFEST = RELEASES / "current-release.json"
if not MANIFEST.is_symlink() and not MANIFEST.is_file():
    MANIFEST = RELEASES / "depth01/release.json"
    if not MANIFEST.is_file():
        MANIFEST = RELEASES / "release01/release.json"


def verify(record, root):
    errors = []
    for name, expected in record["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            errors.append({"file": name, "reason": "missing or outside project"})
            continue
        with path.open("rb") as stream:
            hasher = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
        if hasher.hexdigest() != expected:
            errors.append({"file": name, "reason": "sha256 mismatch"})
    return {"checked": len(record["files"]), "errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["show", "verify"])
    args = parser.parse_args()
    record = json.loads(MANIFEST.read_bytes())
    if args.action == "show":
        print(json.dumps(record["contracts"], ensure_ascii=False, indent=2))
        return 0
    result = verify(record, ROOT)
    print(json.dumps(result, ensure_ascii=False))
    return int(bool(result["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
