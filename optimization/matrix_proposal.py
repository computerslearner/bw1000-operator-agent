"""Parse a requested matrix edit without evaluating any model-provided Python."""
import ast
from optimization.body_edit import validate


def editable(source):
    """Mask exactly the loop slot of a single registered specialization."""
    tree=ast.parse(source)
    fn,=tree.body
    if not isinstance(fn,ast.FunctionDef):
        raise ValueError("expected a standalone matrix function")
    kernels=[node for node in ast.walk(fn) if isinstance(node,ast.With)]
    if len(kernels)!=1 or len(kernels[0].body)<5:
        raise ValueError("unexpected kernel structure")
    kernel=kernels[0]
    loops=kernel.body[3:-1]
    kernel.body[3:-1]=[ast.Pass()]
    return ast.dump(tree),ast.unparse(ast.Module(body=loops,type_ignores=[]))


def extract(parent,reply):
    if not isinstance(reply,str) or len(reply)>12000 or not reply.isascii():
        raise ValueError("expected short ASCII TileLang source")
    if not reply.lstrip().startswith("def "):
        return validate(reply,True)
    mask,body=editable(reply.strip())
    if mask!=editable(parent)[0]:
        raise ValueError("protected interface or epilogue changed")
    return validate(body,True)


def compiler_error(text):
    """Keep a concrete diagnostic instead of trailing asynchronous info messages."""
    errors=[s.strip() for s in text.splitlines() if "error:" in s.lower()]
    names=[s for s in errors if "undeclared identifier" in s.lower()]
    if names:
        return "compiler: "+names[0].split("error:",1)[-1].strip()[:220]+". Change load path."
    return "compiler: "+(errors[0][-260:] if errors else text[-260:])


def check_intent(hypothesis,before,after):
    """Catch a claim of *adding* pipelining while both programs are serial."""
    if not isinstance(hypothesis,str) or len(hypothesis.strip())<6:
        raise ValueError("give one testable change")
    hint=hypothesis.lower()
    if ("T.Pipelined" not in before and "T.Pipelined" not in after and
            any(x in hint for x in ("改为 t.pipelined","改成 t.pipelined","加入双级流水",
                                     "add a two-stage pipeline","switch to t.pipelined"))):
        raise ValueError("launch alone does not add a pipeline; use SOURCE for a loop change")
