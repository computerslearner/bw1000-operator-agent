"""List editable parents, campaign shape IDs and engineering comparators from a BW1000 release."""
import argparse
import json
from pathlib import Path

from optimization.candidates import CandidateStore
from optimization.operator_release import MANIFEST
from optimization.release_dispatch import measured_shapes
from runner.contract import ROOT
from runner.observation import digest
from runner.task_registry import get_task_adapter


def targets(manifest=MANIFEST):
    release = json.loads(manifest.read_bytes())
    tasks = {}
    for task, contract in release["contracts"].items():
        if "shape_comparisons" not in contract:
            continue
        adapter = get_task_adapter(task)
        catalog = measured_shapes(release, task)
        directory = ROOT / "tasks" / task
        cases = json.loads((directory / "cases.json").read_bytes())
        axes = catalog["axes"]
        registered = cases["shapes"]
        if contract.get("engineering_context") is not None:
            from runner.engineering import shapes
            registered = shapes(adapter.task, contract["engineering_context"])
        geometry = {tuple(case[k] for k in axes): case["shape_id"] for case in registered}
        cid = contract.get("editable_candidate") or contract.get("candidate")
        if cid:
            parent = CandidateStore().load(cid, task_key=task, task_hash=adapter.contract_descriptor()["task_hash"])
            source = {"candidate": cid, "manifest": parent.manifest_sha256,
                      "files": parent.manifest["files"], "entry": parent.manifest["entry"]}
        else:
            path = ROOT / adapter.default_source
            source = {"entry": str(path.relative_to(ROOT)), "sha256": digest(path)}
        rows = []
        for key, measured in catalog["rows"].items():
            shape = [int(n) for n in key.split("x")]
            rows.append({"shape": shape, "campaign_shape_id": geometry.get(tuple(shape)),
                         "backend": measured["backend"], "artifact": measured["artifact"], "comparisons": measured["comparisons"]})
        tasks[task] = {"axes": axes, "contract": catalog["contract"], "pci": catalog["pci"],
                       "engineering_context": contract.get("engineering_context"),
                       "engineering_evaluation": contract.get("engineering_evaluation"),
                       "comparison_receipt": {"path": str((ROOT/contract["shape_comparisons"]).resolve()),
                                              "sha256": release["files"][contract["shape_comparisons"]]},
                       "editable_source": source, "cases_sha256": digest(directory / "cases.json"),
                       "tolerance_sha256": digest(directory / "tolerance_record.json"), "targets": rows}
    return {"release": str(manifest.resolve().relative_to(ROOT)), "release_sha256": digest(manifest),
            "tasks": tasks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=MANIFEST)
    args = parser.parse_args()
    print(json.dumps(targets(args.release), ensure_ascii=False, indent=2))

