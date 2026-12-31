"""Check ReduceSum precision on gfx936 by reassembling compiler output against the measured ELF."""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from agent.hip_forge_runtime import read, require, sha
from optimization.hip_compiler import DTKHipccBackend
from optimization.hip_geometry_routing import graph_map
from runner.compiler import _executable_digest
from runner.contract import ROOT


def opcode_counts(assembly):
    """Count static mnemonics. Generic b64 addresses, helper names and metadata are irrelevant."""
    code = [line.partition(";")[0].partition("//")[0].strip() for line in assembly.splitlines()]
    require(not any(re.match(r"\.(?:incbin|include)\b", line) for line in code), "external assembler input")
    ops = Counter(line.split()[0] for line in code if re.match(r"^[vs]_[a-z0-9_]+\s", line))
    require("s_endpgm" in code and any(k.startswith("v_") for k in ops), "incomplete assembly")
    return {fmt: {op: n for op, n in sorted(ops.items()) if fmt in op.split("_")} for fmt in ("f32", "f64")}


def bind_text(elf, assembly, assembled, graph):
    """The compiler can emit different bytes with -S. Refuse attribution if any text differs."""
    elf_hash = hashlib.sha256(elf).hexdigest()
    text = _executable_digest(elf)
    require(graph["elf_sha256"] == [elf_hash] and text and graph["text_sha256"] == [text]
            and _executable_digest(assembled) == text, "executable or assembler mismatch")
    return {"elf": elf_hash, "text": text, "assembly": hashlib.sha256(assembly.encode()).hexdigest(),
            "static": opcode_counts(assembly), "metadata_fp64_status": (graph.get("resources") or {}).get("fp64_status")}


def rebuild(source, graph, scratch):
    with TemporaryDirectory(dir=scratch, prefix="check-isa-") as folder:
        tmp = Path(folder)
        result = DTKHipccBackend().compile_code_object(source.read_text(encoding="utf8"), tmp, "verify",
                                                       emit_assembly=True)
        assembly = result.asm_text
        require(assembly and '.amdgcn_target "amdgcn-amd-amdhsa--gfx936:sramecc+"' in assembly,
                "unexpected or unavailable gfx936 assembly")
        opcode_counts(assembly)
        obj = tmp / "verify.o"
        subprocess.run(["/opt/dtk/dcc/bin/clang", "-cc1as", "-triple", "amdgcn-amd-amdhsa", "-target-cpu",
                        "gfx936", "-target-feature", "+sramecc", "-filetype", "obj", "verify.s", "-o", str(obj)],
                       cwd=tmp, capture_output=True, check=True, timeout=90)
        return bind_text(result.elf_bytes, assembly, obj.read_bytes(), graph)


def inspect(receipt, scratch, cache):
    """Run after independent report verification. Cache entries are shared only within this process."""
    path = Path(receipt["report"]).resolve()
    require(path.is_relative_to(ROOT / "reports/evaluations") and sha(path) == receipt["report_sha256"],
            "foreign measurement")
    raw = read(path)
    require(raw["task_key"] == "reduce_sum_v1" and raw["source_candidate_id"] == receipt["candidate_id"]
            and raw["status"] == "provisional_pass" and raw["precision_settings"]["mcpu"] == "gfx936",
            "unexpected measurement")
    graphs = graph_map(raw)
    by_shape = {tuple(b["shape"]): b for b in raw["compile"]["shapes"]}
    shapes = {}
    for r in raw["coverage"]:
        sid = r["shape_id"]
        graph = graphs[sid]
        source = Path(by_shape[tuple(r["values"])]["generated_source"]).resolve()
        require(source.parent == path.parent / "generated", "unknown compiler input")
        key = sha(source), graph["elf_sha256"][0]
        if key not in cache:
            cache[key] = rebuild(source, graph, scratch)
        item = cache[key]
        require(graph["elf_sha256"] == [item["elf"]] and graph["text_sha256"] == [item["text"]]
                and item["metadata_fp64_status"] == (graph.get("resources") or {}).get("fp64_status"),
                "cached executable mismatch")
        shapes[sid] = dict(item, source=key[0], dims=r["values"])
    require(len(shapes) == 10, "incomplete shape set")
    return {"candidate": receipt["candidate_id"], "report": receipt["report_sha256"], "shapes": shapes,
            "fp64_shapes": sorted(sid for sid, r in shapes.items() if r["static"]["f64"])}
