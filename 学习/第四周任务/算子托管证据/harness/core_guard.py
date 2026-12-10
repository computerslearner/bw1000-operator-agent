"""Zero-Core-Edit SHA-256 integrity guard for /srv/shaowenjie-storage/hlk."""
import argparse
import hashlib
import json
import os
from pathlib import Path

PROTECTED = (
    "README.md",
    "agent", "analysis", "benchmarks", "configs", "docs", "env",
    "examples", "kernels", "optimization", "packages", "runner",
    "runtime", "schemas", "scripts", "src", "tasks", "tests", "third_party",
)


def snapshot_core(root: Path) -> dict[str, str]:
    root = Path(root)
    manifest: dict[str, str] = {}
    for entry in PROTECTED:
        target = root / entry
        if not target.exists():
            continue
        if target.is_file() and not target.is_symlink():
            manifest[entry] = hashlib.sha256(target.read_bytes()).hexdigest()
        elif target.is_dir() and not target.is_symlink():
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = sorted(d for d in dirnames if not (Path(dirpath) / d).is_symlink())
                for fn in sorted(filenames):
                    fp = Path(dirpath) / fn
                    if fp.is_file() and not fp.is_symlink():
                        rel = fp.relative_to(root).as_posix()
                        manifest[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()
    return dict(sorted(manifest.items()))


def verify_core(root: Path, baseline: dict[str, str]) -> None:
    current = snapshot_core(Path(root))
    base_keys = set(baseline)
    curr_keys = set(current)
    added = sorted(curr_keys - base_keys)
    removed = sorted(base_keys - curr_keys)
    modified = sorted(k for k in (base_keys & curr_keys) if baseline[k] != current[k])
    if added or removed or modified:
        parts = []
        if modified:
            parts.append(f"modified ({len(modified)}): {modified[:5]}")
        if added:
            parts.append(f"new files ({len(added)}): {added[:5]}")
        if removed:
            parts.append(f"deleted files ({len(removed)}): {removed[:5]}")
        raise RuntimeError("Core directory integrity violation: " + "; ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/srv/shaowenjie-storage/hlk")
    parser.add_argument("--snapshot", help="Write baseline manifest JSON")
    parser.add_argument("--verify", help="Verify against baseline manifest JSON")
    args = parser.parse_args()
    root = Path(args.root)
    if args.snapshot:
        data = snapshot_core(root)
        Path(args.snapshot).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"SNAPSHOT_SAVED: {len(data)} files")
    if args.verify:
        baseline = json.loads(Path(args.verify).read_text(encoding="utf-8"))
        verify_core(root, baseline)
        print(f"CORE_CLEAN: 0 modifications, 0 new files, 0 deleted files (checked {len(baseline)} files)")


if __name__ == "__main__":
    main()
