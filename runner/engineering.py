"""Frozen engineering shapes supplement each task's unchanged numerical contract."""
import hashlib
import json
from pathlib import Path

from runner.contract import ROOT,hash_files
from runner.observation import digest


def bound(reference):
    path=Path(reference["path"]).resolve()
    if not path.is_relative_to(ROOT/"results/engineering") or digest(path)!=reference["sha256"]:
        raise ValueError("engineering context or release changed")
    return path


def catalog(task,release_ref):
    release=json.loads(bound(release_ref).read_bytes())
    name=release["contracts"][task.key]["shape_comparisons"]
    path=(ROOT/name).resolve()
    if not path.is_relative_to(ROOT/"results/engineering") or digest(path)!=release["files"][name]:
        raise ValueError("engineering comparison changed")
    record=json.loads(path.read_bytes())["tasks"][task.key]
    if record["axes"]!=list(task.dimensions):
        raise ValueError("engineering shape axes differ")
    tolerance=json.loads((task.directory/"tolerance_record.json").read_bytes())
    if record["oracle"]!=digest(task.directory/"reference.py") or record["contract"]!=tolerance["version"] or any(tolerance[k]!=v for k,v in record["tolerance"].items()):
        raise ValueError("engineering numerical contract differs")
    return record,path


def expected_shapes(task,record):
    original=json.loads((task.directory/"cases.json").read_bytes())["shapes"]
    by_geometry={tuple(r[a] for a in task.dimensions):r["shape_id"] for r in original}
    rows=[]
    for key in record["rows"]:
        values=tuple(int(n) for n in key.split("x"))
        if len(values)!=len(task.dimensions) or any(n<=0 for n in values):
            raise ValueError("invalid engineering geometry")
        identifier=by_geometry.get(values,"E"+hashlib.sha256(key.encode()).hexdigest()[:10])
        rows.append(dict(shape_id=identifier,**dict(zip(task.dimensions,values))))
    return rows


def create(task,release_path,path,*,regressions=()):
    release_path=Path(release_path).resolve()
    ref=dict(path=str(release_path),sha256=digest(release_path))
    record,_=catalog(task,ref)
    value=dict(schema=1,task=task.key,contract_hash=hash_files([p for p in task.directory.iterdir() if p.is_file()]),
               release=ref,shapes=expected_shapes(task,record))
    if regressions:
        value["regressions"] = list(regressions)
    from optimization.mechanism_trial import freeze
    freeze(path,value)
    return dict(path=str(path.resolve()),sha256=digest(path))


def load(task,reference):
    path=bound(reference)
    value=json.loads(path.read_bytes())
    if value["schema"]!=1 or value["task"]!=task.key or value["contract_hash"]!=hash_files([p for p in task.directory.iterdir() if p.is_file()]):
        raise ValueError("engineering context belongs to a different task")
    record,_=catalog(task,value["release"])
    if value["shapes"]!=expected_shapes(task,record):
        raise ValueError("engineering shapes differ from the frozen release")
    names=value.get("regressions",[])
    if len(names)!=len(set(names)) or any(name!="projection_affine_59007" or task.key!="matmul_bias_silu_v1" for name in names):
        raise ValueError("unknown engineering regression")
    return value


def regression_rows(task,reference):
    value=load(task,reference)
    if "projection_affine_59007" not in value.get("regressions",[]):return []
    return [dict(shape_id="D05",M=128,N=2048,K=512,seed=59007,pattern="affine_rounding",
                 case_id="D05-affine-rounding-s59007",input_transform="negate_first")]


def shapes(task,reference=None):
    original=json.loads((task.directory/"cases.json").read_bytes())["shapes"]
    if reference is None:return original
    extra=load(task,reference)["shapes"]
    original_ids={row["shape_id"] for row in original}
    return original+[row for row in extra if row["shape_id"] not in original_ids]


def dependencies(task,reference):
    value=load(task,reference)
    _,comparison=catalog(task,value["release"])
    return [bound(reference),bound(value["release"]),comparison]

