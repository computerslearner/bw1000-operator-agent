"""Register reviewed source bundles and apply patches to independent snapshots."""
import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from runner.contract import ROOT, hash_files
from runner.task_registry import get_task_adapter

STORE = ROOT / "results/source_candidates"
SOURCE_LIMIT = 1024 * 1024
PATCH_LIMIT = 256 * 1024
MANIFEST_LIMIT = 64 * 1024
FILE_LIMIT = 32
SUFFIXES = {".py", ".hip", ".h", ".hpp", ".cpp", ".cuh", ".inc"}
PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}")
MODULE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,79}")
DIGEST = re.compile(r"[0-9a-f]{64}")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, indent=2) + "\n").encode()


def source_name(name):
    if not isinstance(name, str):
        raise ValueError("source path must be text")
    path = PurePosixPath(name)
    if (path.as_posix() != name or not 1 <= len(path.parts) <= 8
            or any(not PART.fullmatch(part) or part == "__pycache__" for part in path.parts)
            or any(not MODULE.fullmatch(part) for part in path.parts[:-1])
            or path.suffix not in SUFFIXES
            or (path.suffix == ".py" and not MODULE.fullmatch(path.stem))):
        raise ValueError(f"invalid source path: {name!r}")
    return name


def read_regular(path, limit):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"expected a regular file: {path.name}")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"file exceeds size limit: {path.name}")
    return data


def read_sources(root, names):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("source root must be a directory")
    files = {}
    remaining = SOURCE_LIMIT
    for name in names:
        source_name(name)
        if name in files or len(files) >= FILE_LIMIT:
            raise ValueError("duplicate source path or too many files")
        path = root / name
        for parent in path.parents:
            if parent == root:
                break
            if parent.is_symlink() or not parent.is_dir():
                raise ValueError(f"non-directory source parent: {name}")
        data = read_regular(path, remaining)
        if b"\0" in data:
            raise ValueError(f"expected text source: {name}")
        data.decode("utf-8")
        remaining -= len(data)
        files[name] = data
    return files


def read_tree(root):
    names = []
    if root.is_symlink() or not root.is_dir():
        raise ValueError("source root must be a directory")
    for directory, subdirs, filenames in os.walk(root):
        for name in subdirs:
            if not PART.fullmatch(name) or name == "__pycache__" or (Path(directory) / name).is_symlink():
                raise ValueError(f"invalid source directory: {name}")
        for name in filenames:
            names.append((Path(directory) / name).relative_to(root).as_posix())
            if len(names) > FILE_LIMIT:
                raise ValueError("too many source files")
    return read_sources(root, sorted(names))


def write_sources(root, files):
    root.mkdir()
    for name, data in files.items():
        path = root / source_name(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)


def validate_entry(entry, files):
    if source_name(entry) not in files or not entry.endswith(".py") or Path(entry).name == "__init__.py":
        raise ValueError("candidate entry must be a Python implementation in the bundle")


def valid_digest(value):
    return isinstance(value, str) and bool(DIGEST.fullmatch(value))


def load_manifest(directory):
    raw = read_regular(directory / "manifest.json", MANIFEST_LIMIT)
    manifest = json.loads(raw)
    keys = {"schema_version", "task_key", "task_hash", "entry", "files", "parent_id", "patch_sha256"}
    if not isinstance(manifest, dict) or set(manifest) != keys | {"candidate_id"}:
        raise ValueError("invalid source manifest fields")
    identity = {key: manifest[key] for key in keys}
    if (manifest["schema_version"] != 1 or manifest["candidate_id"] != sha256(json_bytes(identity))
            or raw != json_bytes(manifest)):
        raise ValueError("candidate manifest identity mismatch")
    if not valid_digest(manifest["task_hash"]):
        raise ValueError("invalid candidate task hash")
    parent, patch = manifest["parent_id"], manifest["patch_sha256"]
    if (parent is None) != (patch is None) or (parent is not None and not (
            valid_digest(parent) and valid_digest(patch))):
        raise ValueError("invalid patch lineage")
    hashes = manifest["files"]
    if (not isinstance(hashes, dict) or not 1 <= len(hashes) <= FILE_LIMIT
            or not all(valid_digest(value) for value in hashes.values())):
        raise ValueError("invalid source file hashes")
    validate_entry(manifest["entry"], hashes)
    return manifest, sha256(raw)


def verify_bundle(directory, *, candidate_id=None, task_key=None, task_hash=None, manifest_sha256=None):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("invalid candidate directory")
    manifest, digest = load_manifest(directory)
    if candidate_id is not None and candidate_id != manifest["candidate_id"]:
        raise ValueError("candidate directory identity mismatch")
    if manifest_sha256 is not None and manifest_sha256 != digest:
        raise ValueError("candidate manifest hash mismatch")
    if task_key is not None and (manifest["task_key"], manifest["task_hash"]) != (task_key, task_hash):
        raise ValueError("candidate is bound to a different task or contract version")
    files = read_tree(directory / "source")
    if {name: sha256(data) for name, data in files.items()} != manifest["files"]:
        raise ValueError("candidate source file list or hash mismatch")
    patch_path = directory / "change.diff"
    diff = None
    if manifest["parent_id"] is not None:
        diff = read_regular(patch_path, PATCH_LIMIT)
        if sha256(diff) != manifest["patch_sha256"]:
            raise ValueError("candidate patch hash mismatch")
    elif patch_path.exists() or patch_path.is_symlink():
        raise ValueError("unexpected patch for initial candidate")
    return SourceCandidate(directory, manifest, files, digest, diff)


@dataclass(frozen=True)
class SourceCandidate:
    directory: Path
    manifest: dict
    files: dict
    manifest_sha256: str
    diff: bytes | None

    @property
    def id(self):
        return self.manifest["candidate_id"]

    def materialize(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "manifest.json").open("xb") as stream:
            stream.write(json_bytes(self.manifest))
        if self.diff is not None:
            with (directory / "change.diff").open("xb") as stream:
                stream.write(self.diff)
        write_sources(directory / "source", self.files)
        return directory / "source" / self.manifest["entry"]


def task_contract_hash(task_key, shape_spec=None):
    adapter = get_task_adapter(task_key)
    adapter.load_contract("all", shape_spec=shape_spec)
    return adapter.contract_hash(shape_spec)


def encode_unified_diff(lines):
    """Preserve model bytes when a hunk's last source line has no trailing LF."""
    encoded = bytearray()
    for line in lines:
        encoded.extend(line.encode("utf-8"))
        if not line.endswith("\n"):
            encoded.extend(b"\n\\ No newline at end of file\n")
    return bytes(encoded)


def apply_diff(root, diff):
    if not isinstance(diff, bytes) or not diff or len(diff) > PATCH_LIMIT or b"\0" in diff:
        raise ValueError("expected a nonempty text patch within the size limit")
    diff.decode("utf-8")
    for line in diff.splitlines():
        if line.startswith((b"GIT binary patch", b"Binary files ", b"rename ",
                            b"copy ", b"old mode ", b"new mode ")):
            raise ValueError("patch must contain regular text edits, additions or deletions")
        if line.startswith((b"new file mode ", b"deleted file mode ")) and not line.endswith(b" 100644"):
            raise ValueError("patch must use regular non-executable source files")
    # Discover no repository above the staging tree and ignore caller Git settings.
    env = {"PATH": os.defpath, "LC_ALL": "C", "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CEILING_DIRECTORIES": str(root.parent)}
    def run(*args):
        result = subprocess.run(["git", "apply", *args, "-"], input=diff, cwd=root,
                                env=env, capture_output=True, timeout=10)
        if result.returncode:
            error = result.stderr.decode(errors="replace").strip()
            raise ValueError(f"patch rejected by git apply: {error[:600]}")
        return result.stdout

    stats = run("--numstat", "-z").split(b"\0")[:-1]
    if not stats:
        raise ValueError("patch contains no file changes")
    for record in stats:
        added, removed, name = record.split(b"\t", 2)
        if not added.isdigit() or not removed.isdigit():
            raise ValueError("patch must contain text changes")
        source_name(name.decode("utf-8"))
    run("--check")
    run()


class CandidateStore:
    def __init__(self, directory=STORE):
        self.directory = Path(directory).absolute()

    def load(self, candidate_id, *, task_key=None, task_hash=None):
        if not valid_digest(candidate_id):
            raise ValueError("candidate ID must be a SHA-256 digest")
        return verify_bundle(self.directory / candidate_id, candidate_id=candidate_id,
                             task_key=task_key, task_hash=task_hash)

    def register(self, task_key, source_root, entry, include=(), shape_spec=None):
        task_hash = task_contract_hash(task_key, shape_spec)
        files = read_sources(Path(source_root), (entry, *include))
        return self._publish(task_key, task_hash, entry, files)

    def apply(self, task_key, parent_id, diff, shape_spec=None):
        task_hash = task_contract_hash(task_key, shape_spec)
        parent = self.load(parent_id, task_key=task_key, task_hash=task_hash)
        with TemporaryDirectory(prefix="patch-", dir=self.directory) as staging:
            root = Path(staging) / "source"
            write_sources(root, parent.files)
            apply_diff(root, diff)
            files = read_tree(root)
        if files == parent.files:
            raise ValueError("patch leaves the source bundle unchanged")
        return self._publish(task_key, task_hash, parent.manifest["entry"], files,
                             parent_id=parent_id, diff=diff)

    def _publish(self, task_key, task_hash, entry, files, *, parent_id=None, diff=None):
        validate_entry(entry, files)
        manifest = {
            "schema_version": 1, "task_key": task_key, "task_hash": task_hash,
            "entry": entry, "files": {name: sha256(data) for name, data in files.items()},
            "parent_id": parent_id, "patch_sha256": sha256(diff) if diff is not None else None,
        }
        candidate_id = sha256(json_bytes(manifest))
        manifest["candidate_id"] = candidate_id
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / candidate_id
        if target.exists() or target.is_symlink():
            return self.load(candidate_id)
        with TemporaryDirectory(prefix="candidate-", dir=self.directory) as staging:
            directory = Path(staging) / "bundle"
            candidate = SourceCandidate(directory, manifest, files, sha256(json_bytes(manifest)), diff)
            candidate.materialize(directory)
            try:
                directory.rename(target)
            except OSError:
                if not target.exists():
                    raise
        return self.load(candidate_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    register = actions.add_parser("register")
    register.add_argument("--task", required=True)
    register.add_argument("--source-root", type=Path, required=True)
    register.add_argument("--entry", required=True, help="entry path relative to source root")
    register.add_argument("--include", action="append", default=[], help="additional relative path")
    register.add_argument("--shape-spec", help="registered v2 shape specification")
    apply = actions.add_parser("apply")
    apply.add_argument("--task", required=True)
    apply.add_argument("--parent", required=True)
    apply.add_argument("--patch", type=Path, required=True)
    apply.add_argument("--shape-spec", help="registered v2 shape specification")
    show = actions.add_parser("show")
    show.add_argument("candidate_id")
    args = parser.parse_args()
    store = CandidateStore()
    try:
        if args.action == "register":
            candidate = store.register(args.task, args.source_root, args.entry, args.include, args.shape_spec)
        elif args.action == "apply":
            candidate = store.apply(args.task, args.parent, read_regular(args.patch, PATCH_LIMIT), args.shape_spec)
        else:
            candidate = store.load(args.candidate_id)
    except (ValueError, OSError, subprocess.TimeoutExpired) as error:
        parser.error(str(error))
    print(json.dumps(candidate.manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
