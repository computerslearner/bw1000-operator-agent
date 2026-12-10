"""Transport one original model module as ordered, verbatim Python source sections."""
import ast
import hashlib
import json

MODE = "projection_source_sections_v1"
FIELDS = ("module_open","shape_dispatch","kernel_open","short_k","long_k","writeback","compile_return")
SCHEMA = {"type":"object","required":list(FIELDS),"additionalProperties":False,
          "properties":{k:{"type":"string"} for k in FIELDS}}
INSTRUCTION = """Independently write a complete editable TileLang module for the supplied task. Return the specified JSON object. Each field is literal Python with its own indentation and trailing newline. Concatenating your strings in schema order must produce the complete file. You write all source bytes. module_open contains imports and starts the public build function. shape_dispatch computes the host specialization (groups, depth) using measured_dispatch for skinny long K and a serial route for shorter K. kernel_open defines the PrimFunc, launcher, output-to-lane mapping, scalar accumulator initialization and bounds guard. short_k starts a conditional and contains the entire ordinary short reduction. long_k starts its else branch and contains the entire grouped reduction. Use simple serial traversal of group, cycle and within-tile product. Reuse one FP32 partial per group and a FP32 total, with checked tails. Avoid expanding eight partials into nested if/elif statements. writeback applies both contract FP16 roundings, bias and SiLU and writes the caller-owned output. compile_return finishes build and returns the compiled kernel. Do not call reference or target operator libraries, omit code, invent new public signatures or supply prewritten kernels."""

def decode(content):
    from optimization.candidates import SOURCE_LIMIT
    if not isinstance(content,str) or len(content.encode())>SOURCE_LIMIT:
        raise ValueError("missing or oversized source sections")
    def unique(items):
        if len(dict(items)) != len(items):raise ValueError("duplicate source section")
        return dict(items)
    parts=json.loads(content,object_pairs_hook=unique)
    if not isinstance(parts,dict) or set(parts)!=set(FIELDS):
        raise ValueError("source section set differs from contract")
    for field in FIELDS:
        v=parts[field]
        if not isinstance(v,str) or not v.strip():
            raise ValueError("incomplete verbatim source section: "+field)
    separators={k:("\n" if k!=FIELDS[-1] and not parts[k].endswith("\n") else "") for k in FIELDS}
    body="".join(parts[k]+separators[k] for k in FIELDS)
    tree=ast.parse(body)
    cursor=1
    for field in FIELDS:
        end=cursor+(parts[field]+separators[field]).count("\n")
        if field in ("short_k","long_k") and not any(isinstance(n,ast.For) and cursor<=n.lineno<end for n in ast.walk(tree)):
            raise ValueError(field+" lacks an explicit reduction loop")
        cursor=end
    digest=lambda x:hashlib.sha256(x.encode()).hexdigest()
    return body,dict(transport=MODE,raw_sha256=digest(content),source_sha256=digest(body),source_bytes_added=sum(map(len,separators.values())),separators=separators,
                     sections={k:digest(parts[k]) for k in FIELDS})
