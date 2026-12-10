"""Look up a measured same-shape library comparison for a source campaign."""
import json
from runner.contract import ROOT
from runner.observation import digest
from optimization.operator_release import MANIFEST
from optimization.release_dispatch import measured_shapes


def lookup(task, axes, shape, pci, *, manifest=None):
    manifest = MANIFEST if manifest is None else manifest
    release = json.loads(manifest.read_bytes())
    if task not in release["contracts"]:
        return None
    entry = measured_shapes(release, task)
    if not entry or entry["pci"] != pci or entry["axes"] != axes:
        return None
    key = "x".join(map(str,shape))
    if key not in entry["rows"]:
        return None
    if entry["oracle"] != digest(ROOT/"tasks"/task/"reference.py"):
        raise ValueError("task reference differs from the comparison")
    tolerance = json.loads((ROOT/"tasks"/task/"tolerance_record.json").read_bytes())
    if tolerance["version"] != entry["contract"] or any(tolerance[k]!=v for k,v in entry["tolerance"].items()):
        raise ValueError("task tolerance differs from the comparison")
    name = release["contracts"][task]["shape_comparisons"]
    return dict(task=task,axes=axes,shape=shape,pci=pci,contract=entry["contract"],
                measured_candidate=entry["candidate"],comparisons=entry["rows"][key]["comparisons"],
                evidence_sha256=release["files"][name],
                scope="External development comparison. Match the implementation before attribution. Use a fresh pair for the proposed source.")

