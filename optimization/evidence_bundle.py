"""Publish a verifiable local evidence closure without rewriting raw observations."""
import argparse
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

from runner.contract import ROOT
from runner.observation import digest
from runner.process import save


def verify(directory):
    directory=Path(directory).resolve();manifest=json.loads((directory/"manifest.json").read_bytes())
    if manifest.get("schema_version")!=1:raise ValueError("unknown evidence manifest version")
    for name,item in manifest["files"].items():
        path=(directory/name).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or path.is_symlink() or digest(path)!=item["sha256"]:
            raise ValueError("evidence copy changed or is missing: "+name)
    return {"status":"passed","files":len(manifest["files"]),"manifest_sha256":digest(directory/"manifest.json")}


def export(directory, target, *, project_root=ROOT, include_source=True):
    directory=Path(directory).resolve();target=Path(target).resolve();project_root=Path(project_root).resolve()
    if target==directory or target.is_relative_to(directory):raise ValueError("export cannot be inside its input")
    if not directory.is_relative_to(project_root):raise ValueError("evidence input is outside the project")
    if (directory/"project.json").exists() and json.loads((directory/"project.json").read_bytes())["status"]!="completed":
        raise ValueError("project stages have not completed")
    if (target/"manifest.json").exists():verify(target)
    files={};pending=[];parsed=set();external={}
    def add(path,arc=None):
        path=Path(path).resolve()
        if not path.is_relative_to(project_root):raise ValueError("evidence reference escapes project root")
        if not path.is_file():return
        if "__pycache__" in path.parts or path.suffix==".pyc" or path.name.startswith("."):return
        name=arc or (str(path.relative_to(directory)) if path.is_relative_to(directory) else str(path.relative_to(project_root)))
        if name in files and files[name]!=path:raise ValueError("evidence archive name collision")
        if name in files:return
        files[name]=path
        if path.suffix==".json":pending.append(path)
    def tree(path,arc=None):
        path=Path(path)
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file() and not child.is_symlink():add(child,str(Path(arc)/child.relative_to(path)) if arc else None)
        elif path.exists():add(path,arc)
    def visit(value):
        if isinstance(value,dict):
            for root in value.get("_cost_roots",[]):tree(Path(root))
            if {"path","sha256"}<=value.keys() and isinstance(value["path"],str):
                path=Path(value["path"])
                if not path.is_absolute():path=project_root/path
                if not path.is_file() or digest(path)!=value["sha256"]:raise ValueError("bound evidence is missing or changed: "+str(path))
                add(path)
            for item in value.values():visit(item)
        elif isinstance(value,list):
            for item in value:visit(item)
        elif isinstance(value,str):
            if re.fullmatch("[a-f0-9]{64}",value):
                candidate=project_root/"results/source_candidates"/value
                if candidate.is_dir():tree(candidate)
            elif value.startswith(str(project_root)+"/"):
                path=Path(value)
                if not path.is_file():return
                resolved=path.resolve()
                if not resolved.is_relative_to(project_root):
                    external[value]={"resolved_path":str(resolved),"sha256":digest(resolved),"kind":"installed_runtime_dependency"}
                    return
                relative=path.relative_to(project_root)
                if relative.parts[0]=="reports" and len(relative.parts)>2:tree(project_root/Path(*relative.parts[:3]))
                else:add(path)
    tree(directory)
    if include_source:
        tracked=subprocess.check_output(["git","ls-files","-z"],cwd=project_root).decode().split("\0")
        for name in tracked:
            if name:tree(project_root/name,"source/"+name)
    while pending:
        path=pending.pop()
        if path in parsed:continue
        parsed.add(path)
        try:value=json.loads(path.read_bytes())
        except (ValueError,UnicodeDecodeError):continue
        visit(value)
    target.mkdir(parents=True,exist_ok=True)
    previous=json.loads((target/"manifest.json").read_bytes())["files"] if (target/"manifest.json").exists() else {}
    manifest={}
    expected={name:{"source":str(path),"sha256":digest(path),"bytes":path.stat().st_size} for name,path in sorted(files.items())}
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=project_root).decode().strip() if include_source else None
    old=json.loads((target/"manifest.json").read_bytes()) if (target/"manifest.json").exists() else None
    archive=target.with_suffix(".tar.gz")
    if old and old.get("source_commit")==commit and old.get("external_runtime_dependencies",{})==external and {k:v for k,v in old["files"].items() if k!="source.bundle"}==expected and archive.exists():
        expected_hashes={k:v["sha256"] for k,v in old["files"].items()}|{"manifest.json":digest(target/"manifest.json")}
        with tarfile.open(archive,"r:gz") as stream:
            members=stream.getmembers()
            if {m.name for m in members}!=set(expected_hashes):raise ValueError("evidence archive members changed")
            import hashlib
            for member in members:
                if not member.isfile():raise ValueError("non-file archive member")
                reader=stream.extractfile(member)
                checksum=hashlib.sha256()
                for chunk in iter(lambda:reader.read(1024*1024),b""):checksum.update(chunk)
                if checksum.hexdigest()!=expected_hashes[member.name]:
                    raise ValueError("evidence archive content changed")
        return {"status":"exported","files":len(old["files"]),"manifest":{"path":str(target/"manifest.json"),"sha256":digest(target/"manifest.json")},
                "archive":{"path":str(archive),"sha256":digest(archive)},"formal_performance_eligible":False}
    for name,path in sorted(files.items()):
        dest=target/name;checksum=digest(path)
        if dest.exists() and name not in previous and digest(dest)!=checksum:raise ValueError("unowned export path already exists")
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists() or digest(dest)!=checksum:shutil.copyfile(path,dest)
        manifest[name]={"source":str(path),"sha256":checksum,"bytes":path.stat().st_size}
    commit=None
    if include_source:
        commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=project_root).decode().strip()
        bundle=target/"source.bundle"
        subprocess.run(["git","bundle","create",str(bundle),"--all"],cwd=project_root,check=True,capture_output=True)
        manifest["source.bundle"]={"source":"git --all","sha256":digest(bundle),"bytes":bundle.stat().st_size}
    save(target/"manifest.json",{"schema_version":1,"source_root":str(project_root),"input":str(directory),
                               "source_commit":commit,"files":manifest,"external_runtime_dependencies":external,"formal_performance_eligible":False})
    verified=verify(target);archive=target.with_suffix(".tar.gz")
    with tarfile.open(archive,"w:gz",compresslevel=3) as stream:
        for name in sorted([*manifest,"manifest.json"]):stream.add(target/name,arcname=name,recursive=False)
    return {"status":"exported","files":verified["files"],"manifest":{"path":str(target/"manifest.json"),"sha256":digest(target/"manifest.json")},
            "archive":{"path":str(archive),"sha256":digest(archive)},"formal_performance_eligible":False}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("operation",choices=("export","verify"))
    cli.add_argument("directory",type=Path);cli.add_argument("target",type=Path,nargs="?");args=cli.parse_args()
    print(json.dumps(verify(args.directory) if args.operation=="verify" else export(args.directory,args.target)))
