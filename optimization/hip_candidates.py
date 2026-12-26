"""Immutable candidates for HIP source emitted from the frozen G0 generator.

The existing :mod:`optimization.candidates` store is intentionally Python-entry
oriented.  This store keeps generated HIP source and its provenance separate so
that changing a HIP kernel can never silently change the TileLang parent.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping, Sequence

from optimization.candidates import apply_diff, read_regular, read_tree, source_name, write_sources
from runner.contract import ROOT


STORE = ROOT / "results/hip_source_candidates"
SOURCE_NAME = "kernel.hip"
SOURCE_LIMIT = 2 * 1024 * 1024
PATCH_LIMIT = 512 * 1024
MANIFEST_LIMIT = 128 * 1024
SCHEMA_VERSION = "hip-source-candidate-v1"
TRANSFORM_FAMILIES = frozenset({"algorithm_structure", "parallel_mapping", "memory_pipeline"})


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def manifest_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8") + b"\n"


def _digest(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _read_source(path: Path) -> bytes:
    data = read_regular(path, SOURCE_LIMIT)
    if b"\0" in data:
        raise ValueError("HIP source must be text")
    data.decode("utf-8")
    return data


def _identity(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {key: manifest[key] for key in (
        "schema_version", "task_key", "task_hash", "g0_tilelang_source_sha256",
        "g0_generated_hip_sha256", "parent_id", "source_name", "source_sha256",
        "transform_family", "patch_sha256", "provenance",
    )}


def _validate_manifest(manifest: Mapping[str, Any], raw: bytes | None = None) -> None:
    identity_keys = (
        "schema_version", "task_key", "task_hash", "g0_tilelang_source_sha256",
        "g0_generated_hip_sha256", "parent_id", "source_name", "source_sha256",
        "transform_family", "patch_sha256", "provenance",
    )
    if any(key not in manifest for key in identity_keys) or "candidate_id" not in manifest:
        raise ValueError("invalid HIP candidate manifest fields")
    required = set(identity_keys) | {"candidate_id"}
    if set(manifest) != required:
        raise ValueError("invalid HIP candidate manifest fields")
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported HIP candidate manifest schema")
    if manifest["candidate_id"] != sha256(canonical_bytes(_identity(manifest))):
        raise ValueError("HIP candidate identity mismatch")
    if raw is not None and raw != manifest_bytes(manifest):
        raise ValueError("HIP candidate manifest is not canonical")
    for key in ("task_hash", "g0_tilelang_source_sha256", "g0_generated_hip_sha256", "source_sha256"):
        if not _digest(manifest[key]):
            raise ValueError(f"invalid HIP candidate digest: {key}")
    parent, patch = manifest["parent_id"], manifest["patch_sha256"]
    if parent is None:
        if patch is not None or manifest["transform_family"] != "G0":
            raise ValueError("G0 candidate must not have a patch or transform family")
    elif not (_digest(parent) and _digest(patch)):
        raise ValueError("invalid HIP candidate patch lineage")
    if manifest["source_name"] != SOURCE_NAME:
        raise ValueError("HIP candidate source must be kernel.hip")
    if manifest["transform_family"] != "G0" and manifest["transform_family"] not in TRANSFORM_FAMILIES:
        raise ValueError("unknown HIP transform family")
    if not isinstance(manifest["provenance"], Mapping):
        raise ValueError("HIP candidate provenance must be an object")
    scope = manifest["provenance"].get("shape_scope")
    if scope is not None:
        if not isinstance(scope, Mapping) or not isinstance(scope.get("shape_id"), str) or not scope["shape_id"]:
            raise ValueError("HIP candidate shape_scope must contain a non-empty shape_id")
        values = scope.get("shape_values")
        if values is not None and (
            not isinstance(values, list) or not values or any(type(value) is not int or value <= 0 for value in values)
        ):
            raise ValueError("HIP candidate shape_scope.shape_values must be positive integers")
        if scope.get("role") not in ("candidate", "fallback", "control"):
            raise ValueError("HIP candidate shape_scope.role is invalid")
        if scope.get("source_is_shape_specialized") is not True:
            raise ValueError("shape-specialized HIP candidates must declare source_is_shape_specialized")


@dataclass(frozen=True)
class HIPSourceCandidate:
    directory: Path
    manifest: dict[str, Any]
    source: str
    manifest_sha256: str
    patch: bytes | None = None

    @property
    def id(self) -> str:
        return self.manifest["candidate_id"]

    @property
    def source_sha256(self) -> str:
        return self.manifest["source_sha256"]

    @property
    def shape_id(self) -> str | None:
        """Return the explicit generated-HIP shape binding, when present.

        Historical v1 candidates predate shape binding and deliberately return
        ``None``.  New candidates must carry ``provenance.shape_scope``.
        """
        scope = self.manifest.get("provenance", {}).get("shape_scope")
        return scope.get("shape_id") if isinstance(scope, Mapping) else None

    def materialize(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "manifest.json").write_bytes(manifest_bytes(self.manifest))
        (directory / "source").mkdir()
        (directory / "source" / SOURCE_NAME).write_text(self.source, encoding="utf-8", newline="\n")
        if self.patch is not None:
            (directory / "change.diff").write_bytes(self.patch)
        return directory / "source" / SOURCE_NAME


class HIPCandidateStore:
    def __init__(self, directory: Path | str = STORE):
        self.directory = Path(directory).absolute()

    def load(self, candidate_id: str, *, task_key: str | None = None,
             task_hash: str | None = None) -> HIPSourceCandidate:
        if not _digest(candidate_id):
            raise ValueError("HIP candidate ID must be a SHA-256 digest")
        directory = self.directory / candidate_id
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("HIP candidate directory does not exist")
        raw = read_regular(directory / "manifest.json", MANIFEST_LIMIT)
        manifest = json.loads(raw)
        _validate_manifest(manifest, raw)
        if manifest["candidate_id"] != candidate_id:
            raise ValueError("HIP candidate directory identity mismatch")
        if task_key is not None and (manifest["task_key"], manifest["task_hash"]) != (task_key, task_hash):
            raise ValueError("HIP candidate is bound to a different task or contract")
        source_path = directory / "source" / manifest["source_name"]
        source_bytes = _read_source(source_path)
        if sha256(source_bytes) != manifest["source_sha256"]:
            raise ValueError("HIP candidate source hash mismatch")
        source_dir = directory / "source"
        if set(read_tree(source_dir)) != {SOURCE_NAME}:
            raise ValueError("HIP candidate source tree contains unexpected files")
        patch = None
        patch_path = directory / "change.diff"
        if manifest["parent_id"] is not None:
            patch = read_regular(patch_path, PATCH_LIMIT)
            if sha256(patch) != manifest["patch_sha256"]:
                raise ValueError("HIP candidate patch hash mismatch")
        elif patch_path.exists() or patch_path.is_symlink():
            raise ValueError("G0 candidate must not contain a patch")
        return HIPSourceCandidate(directory, manifest, source_bytes.decode("utf-8"), sha256(raw), patch)

    def register_g0(self, *, task_key: str, task_hash: str, tilelang_source_sha256: str,
                    hip_source: str, provenance: Mapping[str, Any],
                    shape_id: str | None = None,
                    shape_values: Sequence[int] | None = None,
                    shape_role: str = "fallback") -> HIPSourceCandidate:
        if not isinstance(hip_source, str) or not hip_source.strip():
            raise ValueError("G0 HIP source must be non-empty text")
        source = hip_source.encode("utf-8")
        if len(source) > SOURCE_LIMIT or b"\0" in source:
            raise ValueError("invalid G0 HIP source")
        if not _digest(task_hash) or not _digest(tilelang_source_sha256):
            raise ValueError("task and TileLang source hashes are required")
        provenance_value = dict(provenance)
        if shape_id is not None:
            if not isinstance(shape_id, str) or not shape_id:
                raise ValueError("shape_id must be a non-empty string")
            if shape_values is not None:
                if (not isinstance(shape_values, Sequence) or isinstance(shape_values, (str, bytes))
                        or not shape_values or any(type(value) is not int or value <= 0 for value in shape_values)):
                    raise ValueError("shape_values must be positive integer dimensions")
                values = [int(value) for value in shape_values]
            else:
                values = None
            provenance_value["shape_scope"] = {
                "shape_id": shape_id,
                "shape_values": values,
                "role": shape_role,
                "source_is_shape_specialized": True,
            }
        manifest = {
            "schema_version": SCHEMA_VERSION, "task_key": task_key, "task_hash": task_hash,
            "g0_tilelang_source_sha256": tilelang_source_sha256,
            "g0_generated_hip_sha256": sha256(source), "parent_id": None,
            "source_name": SOURCE_NAME, "source_sha256": sha256(source),
            "transform_family": "G0", "patch_sha256": None, "provenance": provenance_value,
        }
        return self._publish(manifest, source, None)

    def apply_patch(self, parent_id: str, patch: bytes, *, transform_family: str,
                    provenance: Mapping[str, Any] | None = None,
                    shape_id: str | None = None) -> HIPSourceCandidate:
        if transform_family not in TRANSFORM_FAMILIES:
            raise ValueError("unknown HIP transform family")
        if not isinstance(patch, bytes) or not patch or len(patch) > PATCH_LIMIT:
            raise ValueError("HIP patch must be non-empty bytes within the size limit")
        parent = self.load(parent_id)
        with TemporaryDirectory(prefix="hip-patch-", dir=self.directory if self.directory.exists() else None) as tmp:
            root = Path(tmp) / "source"
            root.mkdir()
            (root / SOURCE_NAME).write_text(parent.source, encoding="utf-8", newline="\n")
            apply_diff(root, patch)
            files = read_tree(root)
            if set(files) != {SOURCE_NAME}:
                raise ValueError("HIP patch may only edit kernel.hip")
            source = files[SOURCE_NAME]
        if source == parent.source.encode("utf-8"):
            raise ValueError("HIP patch leaves source unchanged")
        merged_provenance = {**parent.manifest["provenance"], **dict(provenance or {})}
        if shape_id is not None:
            parent_shape = parent.shape_id
            if parent_shape is not None and parent_shape != shape_id:
                raise ValueError(f"HIP patch shape binding mismatch: parent={parent_shape}, requested={shape_id}")
            inherited_scope = merged_provenance.get("shape_scope")
            if isinstance(inherited_scope, Mapping):
                merged_provenance["shape_scope"] = {
                    **dict(inherited_scope), "shape_id": shape_id, "role": "candidate",
                }
            else:
                merged_provenance["shape_scope"] = {
                    "shape_id": shape_id,
                    "shape_values": None,
                    "role": "candidate",
                    "source_is_shape_specialized": True,
                }
        manifest = {
            "schema_version": SCHEMA_VERSION, "task_key": parent.manifest["task_key"],
            "task_hash": parent.manifest["task_hash"],
            "g0_tilelang_source_sha256": parent.manifest["g0_tilelang_source_sha256"],
            "g0_generated_hip_sha256": parent.manifest["g0_generated_hip_sha256"],
            "parent_id": parent.id, "source_name": SOURCE_NAME, "source_sha256": sha256(source),
            "transform_family": transform_family, "patch_sha256": sha256(patch),
            "provenance": merged_provenance,
        }
        return self._publish(manifest, source, patch)

    def _publish(self, manifest: dict[str, Any], source: bytes, patch: bytes | None) -> HIPSourceCandidate:
        manifest["candidate_id"] = sha256(canonical_bytes(manifest))
        _validate_manifest(manifest)
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / manifest["candidate_id"]
        if target.exists():
            return self.load(manifest["candidate_id"])
        with TemporaryDirectory(prefix="hip-candidate-", dir=self.directory) as tmp:
            candidate = HIPSourceCandidate(Path(tmp) / "bundle", manifest, source.decode("utf-8"), "", patch)
            candidate.materialize(candidate.directory)
            candidate.directory.rename(target)
        return self.load(manifest["candidate_id"])

