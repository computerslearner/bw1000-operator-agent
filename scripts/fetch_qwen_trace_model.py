"""Fetch public, per-file revision/SHA-pinned Qwen2.5-7B runtime dependencies."""
import argparse,concurrent.futures,hashlib,json,os,time,urllib.request
from pathlib import Path


def checksum(path):
    h=hashlib.sha256()
    with path.open("rb") as s:
        for chunk in iter(lambda:s.read(8*2**20),b""):h.update(chunk)
    return h.hexdigest()


def fetch(metadata,directory):
    directory.mkdir(parents=True,exist_ok=True)
    files=json.loads(metadata.read_bytes())["Data"]["Files"]
    allowed={"config.json","generation_config.json","model.safetensors.index.json","tokenizer.json","tokenizer_config.json","vocab.json","merges.txt","LICENSE"}
    chosen=[x for x in files if x["Path"] in allowed or x["Path"].startswith("model-000") and x["Path"].endswith(".safetensors")]
    if len([x for x in chosen if x["Path"].endswith(".safetensors")])!=4:raise ValueError("expected exactly four pinned shards")
    def one(row):
        name=row["Path"]
        if Path(name).name!=name:raise ValueError("unsafe model filename")
        dest=directory/name
        info={"file":name,"size_bytes":row["Size"],"sha256":row["Sha256"],"revision":row["Revision"],
              "url":"https://modelscope.cn/models/Qwen/Qwen2.5-7B/resolve/"+row["Revision"]+"/"+name}
        if dest.exists():
            if dest.stat().st_size!=row["Size"] or checksum(dest)!=row["Sha256"]:raise ValueError("existing cache file differs; preserve it: "+name)
            return {**info,"cache_hit":True}
        start=time.time();partial=dest.with_suffix(dest.suffix+".part")
        for attempt in range(2):
            try:
                with urllib.request.urlopen(info["url"],timeout=60) as source,partial.open("wb") as target:
                    while True:
                        block=source.read(8*2**20)
                        if not block:break
                        target.write(block)
                if partial.stat().st_size!=row["Size"] or checksum(partial)!=row["Sha256"]:raise ValueError("download size or digest differs")
                partial.replace(dest)
                print(name,"verified",dest.stat().st_size,flush=True)
                return {**info,"cache_hit":False,"attempts":attempt+1,"seconds":time.time()-start}
            except OSError:
                if attempt:raise
        raise RuntimeError("download failed")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        rows=list(executor.map(one,chosen))
    result={"model":"Qwen/Qwen2.5-7B","source":"public ModelScope mirror, per-file revisions and publisher SHA-256","metadata_sha256":checksum(metadata),"directory":str(directory),"files":rows,"completed_unix":time.time()}
    (directory/"hlk-model-manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("metadata",type=Path);p.add_argument("directory",type=Path);a=p.parse_args()
    print(json.dumps(fetch(a.metadata,a.directory)))
