"""Read-only reconciliation of handoff02; never imports a model or device runner."""
import argparse
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

OWNER = Path("results/engineering/operator_skills/handoff02")
PROTOCOL_SHA = "bbe96c5a973fb5ff6ed41941d4c1376e4f59f5abd05ec6bea6c0c4e7b28c0a16"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()


def historical_audit(current, expected):
    previous = copy.deepcopy(current)
    for row in previous["rows"]:
        row.pop("source_reconstruction", None)
        row.pop("preflight_rejected_sources", None)
    data = encoded(previous)
    if sha(data) != expected:
        raise ValueError("The documented reconstruction-field change does not explain the old digest")
    return data


def source_text(text):
    if text.lstrip().startswith("```"):
        match = re.fullmatch(r"[ \t\r\n]*```(?:python|py)?[ \t]*\r?\n([\s\S]*\r?\n)```[ \t\r\n]*", text, re.I)
        if not match or re.search(r"^[ \t]*```",match[1],re.M):
            raise ValueError("not one complete source fence")
        return match[1]
    if "```" in text:
        raise ValueError("prose/source salvage is not allowed")
    return text


def model_edits(files, edits):
    updated = {name:data.decode() for name,data in files.items()}
    for edit in edits:
        name = edit["path"]
        if name not in updated or PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts:
            raise ValueError("edit outside supplied source")
        before,after = edit["before"],edit["after"]
        if not before: raise ValueError("empty source match")
        pattern = re.escape(before)+(r"(?:\n|\Z)" if not before.endswith("\n") else "")
        text = updated[name]
        matches = list(re.finditer(r"^(?=("+pattern+r"))",text,re.M))
        if len(matches) != 1: raise ValueError("edit must match one complete-line region")
        start,end = matches[0].span(1)
        if text[start:end].endswith("\n") and after and not after.endswith("\n"): after += "\n"
        updated[name] = text[:start]+after+text[end:]
    return {name:text.encode() for name,text in updated.items()}


def verify_manifest(raw, files):
    value = json.loads(raw)
    identity = {key:child for key,child in value.items() if key != "candidate_id"}
    canonical = lambda obj:(json.dumps(obj,sort_keys=True,ensure_ascii=True,indent=2)+"\n").encode()
    if sha(canonical(identity)) != value["candidate_id"] or canonical(value) != raw:
        raise ValueError("candidate manifest identity mismatch")
    if {name:sha(data) for name,data in files.items()} != value["files"]:
        raise ValueError("candidate source differs from manifest")
    return value


class Evidence:
    def __init__(self, root, output):
        self.root,self.output = Path(root).resolve(),Path(output).resolve()
        self.index,self.cache = {},{}

    def take(self, item):
        path = Path(item["path"] if isinstance(item,dict) else item)
        if not path.is_absolute(): path = self.root/path
        path = path.resolve()
        if not path.is_relative_to(self.root) or path.is_relative_to(self.output):
            raise ValueError("evidence outside source root or inside derived output")
        if any(token in part.lower() for part in path.parts for token in ("sealed","blind","private")):
            raise ValueError("independent final evaluation material is excluded")
        data = path.read_bytes()
        digest = sha(data)
        if isinstance(item,dict) and digest != item["sha256"]:
            raise ValueError("frozen reference differs: "+str(path))
        key = path.relative_to(self.root).as_posix()
        old = self.index.get(key)
        if old and old["sha256"] != digest: raise ValueError("source changed during audit: "+key)
        object_name = "objects/"+digest
        dest = self.output/object_name
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if dest.read_bytes() != data: raise ValueError("object digest collision")
        else: dest.write_bytes(data)
        self.index[key] = dict(path=str(path),sha256=digest,object=object_name)
        return data,self.index[key]

    def read(self, item):
        raw,binding = self.take(item)
        return json.loads(raw),binding

    def candidate(self, cid):
        if cid in self.cache: return self.cache[cid]
        if not re.fullmatch(r"[a-f0-9]{64}",cid): raise ValueError("invalid candidate ID")
        folder = self.root/"results/source_candidates"/cid
        raw,manifest_ref = self.take(folder/"manifest.json")
        manifest = json.loads(raw)
        files,bindings = {},{}
        for name,digest in manifest["files"].items():
            if PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts:
                raise ValueError("invalid candidate member")
            files[name],bindings[name] = self.take(dict(path=str(folder/"source"/name),sha256=digest))
        verify_manifest(raw,files)
        if manifest["candidate_id"] != cid: raise ValueError("candidate ID differs")
        patch = None
        if manifest["parent_id"]:
            patch = self.take(dict(path=str(folder/"change.diff"),sha256=manifest["patch_sha256"]))[1]
        result = dict(manifest=manifest,manifest_ref=manifest_ref,files=files,source_refs=bindings,patch=patch)
        self.cache[cid] = result
        return result


def physical(reader, request, response, receipt):
    q,qr = reader.read(request);r,rr = reader.read(response);s,sr = reader.read(receipt)
    if s["request_sha256"] != qr["sha256"] or s["response_sha256"] != rr["sha256"]:
        raise ValueError("physical request/response receipt differs")
    if q["model"] != r["model"]: raise ValueError("response model name differs from request")
    return q,r,s,dict(request=qr,response=rr,receipt=sr,response_id=r["id"],model=r["model"])


def generated_lineage(reader, spec):
    chain = spec["original"]["rebuild"]["chain"]
    observations = []
    for entry in chain:
        q,r,s,proof = physical(reader,entry["request"],entry["response"],entry["receipt"])
        if s["status"] != "parsed" or r["choices"][0]["finish_reason"] != "stop":
            raise ValueError("generation source lacks complete parsed response")
        payload = json.loads(q["messages"][-1]["content"])
        if payload.get("generation_policy") != "contract_source_v6" or any(k in payload for k in ("example","example_path","example_sha256")):
            raise ValueError("generation source is not contract-only")
        if q.get("chat_template_kwargs",{}).get("enable_thinking") is not True:
            raise ValueError("generation thinking was disabled")
        candidate = reader.candidate(entry["candidate"])
        text = r["choices"][0]["message"]["content"]
        if entry["kind"] == "source":
            rebuilt = source_text(text).encode()
        elif entry["kind"] == "point_patch":
            parent = reader.candidate(entry["parent"])["files"]["generated.py"].decode()
            decision = json.loads(text)
            if decision["parent_source_sha256"] != sha(parent.encode()): raise ValueError("generation edit parent differs")
            spans = []
            for edit in decision["edits"]:
                if not edit["old"] or parent.count(edit["old"]) != 1: raise ValueError("generation edit is not unique")
                start = parent.index(edit["old"]);spans.append((start,start+len(edit["old"]),edit["new"]))
            spans.sort()
            if any(a[1]>b[0] for a,b in zip(spans,spans[1:])): raise ValueError("generation edits overlap")
            for start,end,new in reversed(spans): parent = parent[:start]+new+parent[end:]
            rebuilt = parent.encode()
        else: raise ValueError("unhandled original generation protocol: "+entry["kind"])
        if rebuilt != candidate["files"]["generated.py"]: raise ValueError("generation response did not rebuild exact source")
        observations.append(dict(**proof,candidate=entry["candidate"],parent=entry["parent"],kind=entry["kind"],
            source_sha256=sha(rebuilt),manual_source_bytes=0))
    if observations[0]["candidate"] != spec["candidate"]: raise ValueError("lineage does not start with K7 candidate")
    return observations


def visibility(payload, mode):
    expert = {"operator_skill_prior","external_library_comparison","historical_screen","historical_screens","source_lifetimes","historical_profile_comparison"}
    timing = {"normal_timing","paired_timing","screen_gate","rank","ranking","best","profile","raw_profile"}
    def walk(value, path=()):
        if isinstance(value,dict):
            for key,child in value.items():
                member = path+(key,)
                if member == ("remaining","profile") and type(child) is int and child == 0: continue
                if key in expert or (mode == "F0" and key in timing): raise ValueError("feedback information leaked")
                if mode == "F0" and key == "outcome" and child not in ("target_scope_mismatch","equivalent_device_code"):
                    raise ValueError("F0 retention outcome leaked")
                walk(child,member)
        elif isinstance(value,list):
            for child in value: walk(child,path)
    walk(payload)
    if mode in ("F0","F1") and ("profile" in payload or "raw_profile" in payload): raise ValueError("unexpected Profile")
    if mode == "F2" and ("raw_profile" not in payload or "profile" in payload): raise ValueError("F2 channel differs")
    if mode == "F3" and ("profile" not in payload or "raw_profile" in payload): raise ValueError("F3 channel differs")


def reconcile(root, output):
    root,output = Path(root).resolve(),Path(output).resolve()
    if (output/"manifest.json").exists(): return verify_revision(output)
    output.mkdir(parents=True,exist_ok=True)
    evidence = Evidence(root,output)
    base = root/OWNER
    original,old_handoff = evidence.read(base/"handoff.json")
    audit,audit_ref = evidence.read(base/"audit.json")
    protocol,protocol_ref = evidence.read(dict(path=str(base/"protocol.json"),sha256=PROTOCOL_SHA))
    matrix,matrix_ref = evidence.read(base/"matrix.json")
    if (matrix["completed_cells"],matrix["expected_cells"],matrix["model_requests"]) != (64,64,128):
        raise ValueError("frozen matrix is not the complete 64-cell/128-request cohort")
    reconstructed = historical_audit(audit,original["audit"]["sha256"])
    (output/"historical-audit.json").write_bytes(reconstructed)
    previous_files = {}
    for name in ("completion.progress.json","execution-finished.json","independent-errors.json","independent-retry.json",
                 "independent-execution-amendment.json","finalize.py","audit.py"):
        previous_files[name] = evidence.take(base/name)[1]
    log = root/"temp/2026-11-30-bw1000-workloads/post-migration-generation/seven-task-fresh-seeds/verified-entry/k7-completion/release/handoff02/completion-2.log"
    previous_files["finalization_failure_log"] = evidence.take(log)[1]
    cfg,_ = evidence.read(protocol["model_config"])
    rows,models,patches,totals = [],[],[],dict(requests=0,tokens=0,model_seconds=0.0)
    modes = {mode:dict(cells=0,requests=0,tokens=0) for mode in ("F0","F1","F2","F3")}
    row_by_id = {row["cell"]["id"]:row for row in audit["rows"]}
    if set(row_by_id) != {c["id"] for c in protocol["cells"]}: raise ValueError("audit cell set differs")
    for cell in protocol["cells"]:
        old = row_by_id[cell["id"]]
        state,sref = evidence.read(old["state"])
        published,_ = evidence.read(old["published"])
        if published["state"] != old["state"] or state["status"] != "stopped": raise ValueError("cell is not terminal")
        spec = protocol["tasks"][cell["task"]]
        if state["baseline"] != spec["candidate"] or state["spec"]["limits"] != protocol["limits"]:
            raise ValueError("cell initial parent or budget differs")
        if state["spec"]["config"] != protocol["model_config"]: raise ValueError("cell model configuration differs")
        if any(state["used"][key] > protocol["limits"][key] for key in state["used"]): raise ValueError("cell budget exceeded")
        profile,_ = evidence.read(base/"tasks"/cell["task"]/"profile.json")
        if state["spec"]["profile"] != (profile if cell["mode"] in ("F2","F3") else None):
            raise ValueError("F2/F3 observations are not from the same capture")
        requests = []
        for request in old["requests"]:
            q,r,s,proof = physical(evidence,request["request"],request["response"],request["receipt"])
            payload = json.loads(q["messages"][-1]["content"])
            if q.get("seed") != cell["seed"] or payload["baseline_id"] != spec["candidate"]:
                raise ValueError("request seed or parent differs")
            if sha(payload["files"]["generated.py"].encode()) != spec["source_sha256"]:
                raise ValueError("request did not receive exact K7 source")
            for key in ("max_tokens","temperature","thinking_token_budget"):
                if q.get(key) != cfg["model"].get(key): raise ValueError("request parameter differs: "+key)
            if q["model"] != cfg["model"]["name"] or q.get("chat_template_kwargs",{}).get("enable_thinking") is not True:
                raise ValueError("request model or thinking mode differs")
            visibility(payload,cell["mode"])
            proof.update(number=request["number"],usage=r["usage"],seconds=s["seconds"],finish_reason=r["choices"][0]["finish_reason"])
            requests.append(proof);models.append(dict(cell=cell["id"],**proof))
        if len(requests) != state["used"]["model"]: raise ValueError("request denominator differs from used budget")
        for turn in state["turns"]:
            action = turn.get("action",{})
            if action.get("kind") not in ("patch","repair"): continue
            request = next(r for r in requests if r["number"] == turn["number"])
            raw = json.loads((output/request["response"]["object"]).read_bytes())
            decision = json.loads(raw["choices"][0]["message"]["content"])
            parent = evidence.candidate(action["candidate_id"])
            child = evidence.candidate(action["child"])
            patch = evidence.take(action["patch"])[1]
            if (decision["parent_id"] != action["candidate_id"] or child["manifest"]["parent_id"] != action["candidate_id"]
                    or child["manifest"]["patch_sha256"] != patch["sha256"]): raise ValueError("model patch lineage differs")
            if model_edits(parent["files"],decision["edits"]) != child["files"]:
                raise ValueError("model edit did not reconstruct recorded child")
            patches.append(dict(cell=cell["id"],turn=turn["number"],parent=action["candidate_id"],child=action["child"],
                response=request["response"],response_id=request["response_id"],patch=patch,
                source_files=child["source_refs"],manifest=child["manifest_ref"],source_rebuilt=True,
                model_hypothesis=decision.get("hypothesis"),expected=decision.get("expected_observation"),
                falsification=decision.get("falsification"),reason=decision.get("reason"),execution_error=turn.get("error")))
        for candidate in old["candidate_records"]:
            bundle = evidence.candidate(candidate["candidate"])
            if bundle["manifest_ref"]["sha256"] != candidate["manifest"]["sha256"]: raise ValueError("candidate manifest differs")
            if candidate.get("evaluation"): evidence.take(candidate["evaluation"])
        for operation in old["operations"]: evidence.take(operation["receipt"])
        token_count = sum(r["usage"]["total_tokens"] for r in requests)
        seconds = sum(r["seconds"] for r in requests)
        if token_count != old["tokens"] or abs(seconds-old["model_seconds"]) > 1e-6: raise ValueError("cost accounting differs")
        totals["requests"] += len(requests);totals["tokens"] += token_count;totals["model_seconds"] += seconds
        mode = modes[cell["mode"]];mode["cells"] += 1;mode["requests"] += len(requests);mode["tokens"] += token_count
        rows.append(dict(cell=cell,state=sref,requests=requests,selected=state["best"],used=state["used"],
                         reason=state.get("reason"),history_counts=old["history_counts"],outcomes=old["outcomes"]))
    if totals["requests"] != 128 or totals["tokens"] != audit["cost"]["tokens"]: raise ValueError("cohort cost differs")
    if abs(totals["model_seconds"]-audit["cost"]["model_seconds"]) > 1e-6: raise ValueError("cohort request time differs")
    if any((row["cells"],row["requests"]) != (16,32) for row in modes.values()): raise ValueError("unbalanced feedback matrix")
    handoffs = {}
    for task,spec in protocol["tasks"].items():
        original_bundle = evidence.candidate(spec["candidate"])
        exported,export_ref = evidence.take(spec["export"]["files"]["generated.py"])
        if exported != original_bundle["files"]["generated.py"] or sha(exported) != spec["source_sha256"]:
            raise ValueError("K7 export and imported candidate differ")
        if original_bundle["manifest_ref"]["sha256"] != spec["manifest"]: raise ValueError("K7 manifest differs")
        lineage = generated_lineage(evidence,spec)
        consumer,cref = evidence.read(base/"tasks"/task/"consumer.json")
        if task == "residual_rmsnorm_v1":
            old,previous = evidence.read(protocol["reused_residual"])
            consumer = old["consumer"]
            if "candidate" not in consumer and "path" in consumer:
                consumer,_ = evidence.read(consumer)
            accepted = old["decision"]["selected_candidate"]
            decision = old["decision"]["verdict"]
            independent_ref = previous;windows = old["comparisons"]
            f3 = None
        else:
            f3 = next(c for c in protocol["cells"] if c["task"] == task and c["handoff"])
            row = row_by_id[f3["id"]]
            independent,independent_ref = evidence.read(row["independent"]["result"])
            if independent["controller_selected"] != row["controller_selected"]: raise ValueError("postselection version differs")
            accepted,decision,windows = independent["accepted"],independent["decision"],independent["windows"]
            for item in independent["processes"]: evidence.take(item)
            for item in independent["packages"]: evidence.take(item)
            evidence.take(independent["expanded_correctness"])
        if consumer["candidate"] != spec["candidate"] or consumer["source_hashes"] != {"generated.py":spec["source_sha256"]}:
            raise ValueError("normal optimization consumer imported a different parent")
        direct,direct_ref = evidence.read(consumer["consumer_report"])
        if not direct.get("passed"): raise ValueError("normal consumer did not pass")
        if direct.get("log"): evidence.take(direct["log"])
        selected = evidence.candidate(accepted)
        old_row = original["tasks"][task]
        if (accepted,decision) != (old_row["accepted"],old_row["decision"]): raise ValueError("revision would change old selection")
        source_dir = output/"sources"/task;source_dir.mkdir(parents=True,exist_ok=True)
        (source_dir/"k7-generated.py").write_bytes(exported)
        (source_dir/"accepted.py").write_bytes(selected["files"]["generated.py"])
        handoffs[task] = dict(k7_candidate=spec["candidate"],k7_source_sha256=spec["source_sha256"],
            k7_manifest=original_bundle["manifest_ref"],original_export=export_ref,generation_model_chain=lineage,
            imported_parent=consumer["candidate"],consumer=cref,direct_call=direct_ref,consumer_pci=consumer["pci"],
            accepted=accepted,accepted_source=selected["source_refs"]["generated.py"],accepted_manifest=selected["manifest_ref"],
            decision=decision,independent=independent_ref,windows=windows,handoff_cell=f3,
            target=spec["target"],regression=spec["regression"],contract=spec["contract"],
            numerical_version=spec["contract"]["numeric_profile"],local_sources=dict(k7=f"sources/{task}/k7-generated.py",accepted=f"sources/{task}/accepted.py"))
    for operation in audit["preparation_operations"]+audit["independent_operations"]: evidence.take(operation["receipt"])
    fixed_audit = dict(version="handoff02-archive-r1",source_audit=audit_ref,cohort=dict(cells=64,requests=128,modes=modes),
        physical_cost=totals,original_cost=audit["cost"],observations_unchanged=True,rows=rows,source_rebuilds=patches,
        new_model_requests=0,new_gpu_processes=0,scope="Known development inputs only; not independent final performance acceptance")
    (output/"audit.json").write_bytes(encoded(fixed_audit))
    handoff = dict(version="handoff02-archive-r1",status="verified_public_development_handoff",predecessor=old_handoff,
        predecessor_audit_reconstructed=dict(path="historical-audit.json",sha256=sha(reconstructed)),
        audit=dict(path="audit.json",sha256=sha((output/"audit.json").read_bytes())),protocol=protocol_ref,matrix=matrix_ref,
        original_failure_records=previous_files,tasks=handoffs,source_selection_changed=False,
        reason="Final audit added source_reconstruction/preflight_rejected_sources after complete handoff was written; preserve both views and bind the new derived audit once",
        new_model_requests=0,new_gpu_processes=0,formal_performance_eligible=False,production_promotion=False)
    (output/"handoff.json").write_bytes(encoded(handoff))
    (output/"model-changes.json").write_bytes(encoded(dict(requests=models,source_rebuilds=patches)))
    (output/"evidence-index.json").write_bytes(encoded(dict(files=evidence.index)))
    if any(sha(Path(row["path"]).read_bytes()) != row["sha256"] for row in evidence.index.values()):
        raise ValueError("original inputs changed during reconciliation")
    summary = ["# handoff02 八题交接归档修订", "", "64/64 轨迹、128 次请求已完成；本修订新增模型/GPU调用均为零。原冻结文件、源码、失败和观测保持不变。", "",
        "旧 handoff 先绑定不含源码重建字段的审计表，最终审计随后添加字段，导致摘要变化和 frozen inputs differ。本包保存可精确还原旧摘要的 historical-audit.json，并将新清单一次绑定到本包 audit.json。", "",
        "| 任务 | 原生成=优化导入父版 | 独立裁决 | 接受源码 SHA-256 |", "|---|---|---|---|"]
    for task,row in handoffs.items():
        summary.append(f"| {task} | `{row['k7_source_sha256']}` | {row['decision']} | `{row['accepted_source']['sha256']}` |")
    summary += ["",f"本批历史成本：{totals['requests']} 次请求，{totals['tokens']} tokens，模型请求时间 {totals['model_seconds']:.3f} 秒。进程成本沿原审计单列，非纯 GPU 核时。", "",
        "每题原稿和接受源码见 sources/，原始模型回复和补丁父子链见 model-changes.json；所有原件的路径、SHA-256及本地内容寻址副本见 evidence-index.json。保留父版表示未确认新收益，不代表模型未尝试修改。", "",
        "Residual+RMSNorm 复用 handoff01 的工程形状裁决；本批其余七题为 D07/D05 开发交接。以上不替代独立最终集、当前部署发布或新的多形状测量。个人掌握情况仍待作者确认。", "",
        "只读复核（可在 Windows 或 HCU 执行，无模型/设备依赖）：", "", "```bash", "python reconcile_handoff02.py verify /path/to/archive-r1", "```", "",
        "[八题清单](handoff.json) · [成本与逐格核验](audit.json) · [模型修改来源](model-changes.json) · [证据索引](evidence-index.json)", ""]
    (output/"README.md").write_text("\n".join(summary),encoding="utf-8")
    script = Path(__file__)
    (output/"reconcile_handoff02.py").write_bytes(script.read_bytes())
    files = {p.relative_to(output).as_posix():sha(p.read_bytes()) for p in sorted(output.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    (output/"manifest.json").write_bytes(encoded(dict(version="handoff02-archive-r1",files=files,original_files=len(evidence.index))))
    return verify_revision(output)


def verify_revision(folder):
    folder = Path(folder).resolve()
    manifest = json.loads((folder/"manifest.json").read_bytes())
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    if actual != set(manifest["files"])|{"manifest.json"}: raise ValueError("revision membership differs")
    for name,digest in manifest["files"].items():
        path = (folder/name).resolve()
        if not path.is_relative_to(folder) or sha(path.read_bytes()) != digest: raise ValueError("revision member differs: "+name)
    if (folder/"handoff.json").exists():
        handoff = json.loads((folder/"handoff.json").read_bytes())
        binding = handoff["audit"]
        if sha((folder/binding["path"]).read_bytes()) != binding["sha256"]: raise ValueError("derived audit binding differs")
        old = handoff["predecessor_audit_reconstructed"]
        if sha((folder/old["path"]).read_bytes()) != old["sha256"]: raise ValueError("historical audit differs")
    return dict(status="verified",files=len(manifest["files"]),manifest_sha256=sha((folder/"manifest.json").read_bytes()),new_model_requests=0,new_gpu_processes=0)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action",required=True)
    build = sub.add_parser("build");build.add_argument("source_root");build.add_argument("output")
    verify = sub.add_parser("verify");verify.add_argument("output")
    args = cli.parse_args()
    result = reconcile(args.source_root,args.output) if args.action == "build" else verify_revision(args.output)
    print(json.dumps(result))


if __name__ == "__main__": main()
