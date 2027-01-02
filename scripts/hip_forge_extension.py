"""Assemble a separate public panel in a fresh deployment. No writes to the original registry."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

from runner.contract import ROOT
from optimization.shape_registry import PUBLIC_SHAPE_SPEC_VERSION


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(data,f,sort_keys=True,indent=2)
        f.write("\n")


def stage(dest: Path):
    dest = dest.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    # The assigned PCI and the evaluator's environment digest must match the parent deployment.
    (dest/"env").mkdir()
    for name in ("device_mapping.json","environment.json","packages.txt","activate.sh"):
        shutil.copyfile(ROOT/"env"/name,dest/"env"/name)
    for folder in ("agent","analysis","optimization","runner","scripts","schemas","configs"):
        for source in sorted((ROOT/folder).rglob("*")):
            if (not source.is_file() or source.suffix not in (".json",".py",".h",".hpp")
                    or source.name == "thesis_dev_v2_shapes.json" or "hip_forge_public" in source.parts
                    or "holdout" in source.name):
                continue
            path = dest/source.relative_to(ROOT)
            path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,path)
    cfg = json.loads((ROOT/"configs/hip_forge_q07.json").read_bytes())
    cards = {v["card"]:v["pci"] for v in cfg["tasks"].values()}
    panel, catalog, placements = [], [], {}
    identities = {}
    for i, ref in enumerate(sorted((ROOT/"configs/hip_forge_public").glob("*/reference.py"))):
        spec = importlib.util.spec_from_file_location("public_reference",ref)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        task = module.TASK
        key = ref.parent.name
        identities[key] = dict(task_id=task.task_id,spec_version=task.spec_version,numeric_profile=task.numeric_profile)
        if key != task.key or key in cfg["tasks"] or len(set(module.public_shapes)) != 10:
            raise ValueError("expected a new contract and ten distinct public rows")
        card = 4 + i%4
        placements[key] = dict(card=card,pci=cards[card],safety=dest.parent.name+"/observations/q02")
        directory = dest/"tasks"/key
        directory.mkdir(parents=True)
        shutil.copyfile(ref,directory/"reference.py")
        public = (task.precision_description+"\n").encode()
        (directory/"contract.md").write_bytes(public)
        write(directory/"eval_config.json",dict(schema_version="1.0",spec_sha256=hashlib.sha256(public).hexdigest(),
              spec_path=f"tasks/{key}/contract.md",worker_timeout_seconds=240,output_limit_bytes=1048576,
              compile_cache="disabled",timing_protocol_id="weekly-v2.0-event-wall-3r-50e-5x50w-seed17"))
        write(directory/"tolerance_record.json",dict(state="provisional",version=task.numeric_profile+"-v1",
                                                     atol=task.atol,rtol=task.rtol))
        catalog.append(dict(task_id=key,path=f"tasks/{key}",status="provisional_implemented",
                       adapter=dict(version=1,task_id=task.task_id,source=f"kernels/{key}.py",
                                    module=f"tasks.{key}.reference")))
        rows = []
        for j, dims in enumerate(module.public_shapes):
            bucket = "small" if j<2 else "medium" if j<6 else "large"
            rows.append(dict(shape_id=f"public_{j+1:02d}",bucket=bucket,family="public_extension",
                             source="public synthetic aligned and tail panel",dtype=task.input_dtype,
                             layout="contiguous",stage=bucket,axes=list(task.dimensions),values=list(dims)))
        panel.append(dict(task_key=key,shapes=rows))
    write(dest/"tasks/task_catalog.json",dict(schema_version="1.0",tasks=catalog))
    spec = dict(spec_version=PUBLIC_SHAPE_SPEC_VERSION,tasks=panel)
    write(dest/"configs/thesis_dev_v2_shapes.json",spec)
    # The runner reads the base contract before applying the supplied shape specification.
    from optimization.v2_contract import contract_manifest
    from runner.weekly import performance_shapes
    for key, identity in identities.items():
        cases = contract_manifest(key,spec=spec)
        write(dest/"tasks"/key/"cases.json",dict(identity,shapes=performance_shapes(cases["rows"]),
                                                  seeds=cases["seeds"],specials=cases["specials"]))
    write(dest/"configs/hip_forge_public_panel.json",placements)
    return placements


def public_contracts():
    from optimization.shape_registry import load_shape_spec, task_shapes
    from optimization.hip_safe_baseline import SPEC
    from runner.task_registry import get_task_adapter
    spec = load_shape_spec()
    if spec["spec_version"] != PUBLIC_SHAPE_SPEC_VERSION:
        raise ValueError("independent public deployment required")
    return {r["task_key"]:(get_task_adapter(r["task_key"]).contract_hash(SPEC),spec["shape_set_sha256"],
                           {s["shape_id"] for s in task_shapes(r["task_key"],spec=spec)}) for r in spec["tasks"]}


if __name__ == "__main__":
    import sys
    print(json.dumps(stage(Path(sys.argv[1]))))
