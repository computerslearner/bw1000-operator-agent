"""Compose a model-authored grouped reduction with its own verified serial parent."""
import ast
import hashlib
import json
import textwrap

from agent.advisor import Advisor
from agent.generation_contract import source_bundle

MODE = "projection_grouped_fragment_v1"
SCHEMA_MODE = "projection_grouped_schema_v1"
SYSTEM = """Return exactly one JSON object with three strings: parent_source_sha256, selection, body. No Markdown or discussion. Write the long-K implementation yourself. selection is ONE Python integer expression over M,N,K, using comparisons, boolean operators and conditional expressions, yielding 1 (original serial path), 4 or 8. Choose a general range rule informed by the measured width anchors. body is unindented multiline TileLang code executed inside the existing T.Kernel when groups > 1. Available: groups, depth (16 for 4, 32 for 8), M,N,K,threads,bx,A,B,acc, T. The parent has cleared acc of shape (threads,), FP32. Produce the complete FP32 product there. Own the loop ordering, tail checks, index mapping, scratch allocation, accumulation, and final group merge. One viable layout uses one extra (threads,) FP32 fragment, clears it once per serial group, uses separate T.Parallel(threads) loops with a common lane index for multiply-add and merge. No epilogue, host statements, per-coordinate fixes or output writes. Use the same code for 4 and 8. The harness supplies the branch, original short path and epilogue. JSON strings must escape newlines. Do not paste the parent or a whole module."""

def sha(source):
    return hashlib.sha256(source.encode()).hexdigest()

def parent_spans(source):
    build, = [s for s in ast.parse(source).body if isinstance(s, ast.FunctionDef) and s.name == "build"]
    kernel, = [s for s in build.body if isinstance(s, ast.FunctionDef) and any(ast.unparse(d) == "T.prim_func" for d in s.decorator_list)]
    scope, = kernel.body
    if not isinstance(scope, ast.With) or not isinstance(scope.items[0].optional_vars, ast.Name) or scope.items[0].optional_vars.id != "bx" or len(scope.body) != 4:
        raise ValueError("unsupported parent kernel layout")
    alloc, clear, reduction, epilogue = scope.body
    if (ast.unparse(alloc) != "acc = T.alloc_fragment((threads,), 'float32')"
            or ast.unparse(clear) != "T.clear(acc)" or not isinstance(reduction, ast.For)
            or ast.unparse(reduction.iter) != "T.serial(K)" or not isinstance(epilogue, ast.For)
            or ast.unparse(epilogue.iter) != "T.Parallel(threads)"
            or set(("A","B","Bias","Out")) != {a.arg for a in kernel.args.args}
            or not all(name in {n.id for n in ast.walk(reduction) if isinstance(n, ast.Name)} for name in ("A","B","acc","bx"))):
        raise ValueError("unsupported parent reduction interface")
    if {"groups","depth"} & {n.id for n in ast.walk(build) if isinstance(n, ast.Name)}:
        raise ValueError("fragment names already used in parent")
    return kernel.decorator_list[0].lineno-1, reduction.lineno-1, reduction.end_lineno, reduction.col_offset

def validate(proposal, parent):
    if not isinstance(proposal, dict) or set(proposal) != {"parent_source_sha256","selection","body"} or proposal["parent_source_sha256"] != sha(parent):
        raise ValueError("fragment parent or fields differ")
    selection, body = proposal["selection"], proposal["body"]
    if not all(isinstance(s,str) and 0 < len(s.encode()) <= 16384 for s in (selection,body)) or len(selection.splitlines()) != 1:
        raise ValueError("invalid fragment size or selector")
    tree = ast.parse(selection, mode="eval")
    allowed = (ast.Expression,ast.IfExp,ast.BoolOp,ast.Compare,ast.Name,ast.Constant,ast.Load,
               ast.And,ast.Or,ast.Not,ast.UnaryOp,ast.Eq,ast.NotEq,ast.Lt,ast.LtE,ast.Gt,ast.GtE)
    for n in ast.walk(tree):
        if not isinstance(n,allowed) or isinstance(n,ast.Name) and n.id not in {"M","N","K"} or isinstance(n,ast.Constant) and type(n.value) != int:
            raise ValueError("selector must use plain integer shape comparisons")
    results = [tree.body]
    while results:
        value = results.pop()
        if isinstance(value,ast.IfExp):
            results.extend((value.body,value.orelse))
        elif not isinstance(value,ast.Constant) or value.value not in (1,4,8):
            raise ValueError("selector outcomes must be 1, 4 or 8")
    body = textwrap.dedent(body).strip("\n")
    block = ast.parse(body)
    immutable = {"A","B","acc","T","groups","depth","M","N","K","threads","bx"}
    denied = (ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Import,ast.ImportFrom,ast.Return,ast.With,
              ast.Try,ast.Raise,ast.Break,ast.Continue,ast.While,ast.Lambda,ast.Global,ast.Nonlocal)
    for n in ast.walk(block):
        if isinstance(n,denied) or isinstance(n,ast.Name) and (n.id in {"Bias","Out","torch","tilelang"} or isinstance(n.ctx,ast.Store) and n.id in immutable):
            raise ValueError("fragment leaves its reduction scope")
        if isinstance(n,ast.Subscript) and isinstance(n.ctx,ast.Store) and isinstance(n.value,ast.Name) and n.value.id in {"A","B"}:
            raise ValueError("fragment writes an input")
        if isinstance(n,ast.Call) and not (isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id == "T"
                and n.func.attr in {"serial","Serial","Parallel","alloc_fragment","alloc_local","clear","Cast","cast","ceildiv","float32","min","max","get_thread_binding"}):
            raise ValueError("unsupported fragment call")
    return selection, body

def assemble(parent, proposal):
    selection, body = validate(proposal, parent)
    head, start, end, indent = parent_spans(parent)
    lines = parent.splitlines(keepends=True)
    prefix = " " * indent
    host = f"    groups = {selection}\n    depth = 32 if groups == 8 else 16\n"
    branch = (prefix + "if groups > 1:\n" + textwrap.indent(body + "\n",prefix+"    ")
              + prefix + "else:\n" + textwrap.indent("".join(lines[start:end]),"    "))
    source = "".join(lines[:head]) + host + "".join(lines[head:start]) + branch + "".join(lines[end:])
    receipt = dict(protocol=MODE,parent_source_sha256=sha(parent),selection_sha256=sha(selection),
                   body_sha256=sha(body),rebuilt_source_sha256=sha(source),parent_loop_lines=[start+1,end],
                   framework=["specialization assignment","group depth from protocol","branch and indentation"])
    return source_bundle(source), receipt

class FragmentAdvisor(Advisor):
    def __init__(self, config, parent):
        schema = None
        if config.get("generation_repair") in (SCHEMA_MODE,"projection_adaptive_edits_v1"):
            schema = {"type":"object","additionalProperties":False,
                      "required":["parent_source_sha256","selection","body"],
                      "properties":{"parent_source_sha256":{"type":"string","enum":[sha(parent)]},
                                    "selection":{"type":"string"},"body":{"type":"string"}}}
        super().__init__(config,system=SYSTEM,response_schema=schema)
        self.parent = parent

    def parse_response(self, raw, request_bytes):
        text, usage = self.decode_response(raw, request_bytes)
        bundle, self.patch_receipt = assemble(self.parent, json.loads(text))
        return bundle, usage

def repair_payload(prompt, feedback, parent, previous):
    observation = feedback["repair_observation"]
    keys = ("stage","status","error","visible_counterexample","compiler_diagnostics","host_list_index","long_k_source_diagnostic","tail_layout_diagnostic","conditional_bound_diagnostic","order_witness")
    info = {k:feedback[k] for k in keys if k in feedback}
    record = previous / "response.json"
    if (previous / "parent_state.json").exists() and record.is_file():
        old = json.loads(record.read_bytes())["choices"][0]["message"].get("content") or ""
        info["previous_fragment_response_tail"] = old[-3200:]
    return dict(task=prompt["task"],generation_policy=prompt["generation_policy"],
                input_order=prompt["input_order"],shape_axes=prompt["shape_axes"],plan=prompt["plan"],
                public_geometry=observation,feedback=info,parent_source=parent,
                parent_source_sha256=sha(parent),output_protocol=MODE)

def select_parent(state, config):
    """Find the first model source and its real joint numerical failure, for fresh trials or forks."""
    from agent.generation_evidence import checked, read
    from optimization.candidates import CandidateStore
    first = state["attempts"][0]
    if state["task"] != "matmul_bias_silu_v1" or not config.get("joint_projection") or not first.get("candidate"):
        return None
    bound = config.get("joint_parent")
    if bound is None:
        if first["status"] != "counterexample_fail" or not first.get("independent_validation"):
            return None
        validation = read(checked(first["independent_validation"]))
        binding = validation["references"].get("public_projection")
        if binding is None or validation["candidate"] != first["candidate"] or not validation["extra_passed"]:
            return None
        bound = {"report":binding,"candidate":first["candidate"]}
    if bound["candidate"] != first["candidate"]:
        return None
    parent = CandidateStore().load(first["candidate"])
    if len(parent.files) != 1:
        return None
    try:
        parent_spans(parent.files[parent.manifest["entry"]].decode())
    except (ValueError, AttributeError):
        return None
    return parent, dict(config,joint_parent=bound)
