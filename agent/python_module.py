"""Adapt a plain Python source reply to the existing HCU source bundle contract."""
import ast
import json
import re

from agent.advisor import Advisor
from optimization.candidates import SOURCE_LIMIT


def python_bundle(content):
    if not isinstance(content, str) or len(content.encode()) > SOURCE_LIMIT:
        raise ValueError("missing or oversized Python source")
    content = content.strip()
    if content.startswith("```"):
        fenced = re.fullmatch(r"```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```", content,
                              flags=re.IGNORECASE | re.DOTALL)
        if not fenced:
            raise ValueError("expected a single complete Python code block")
        content = fenced.group(1)
    tree = ast.parse(content)
    if not any(isinstance(n, ast.FunctionDef) and n.name == "build" for n in tree.body):
        raise ValueError("module has no top-level build function")
    if any(isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and n.value.value is Ellipsis
           for n in ast.walk(tree)):
        raise ValueError("module contains an omitted implementation")
    return {"entry": "generated.py", "files": [{"path": "generated.py", "content": content + "\n"}],
            "build_notes": "Complete Python module returned by the model",
            "reason": "Plain-source generation from the task contract"}


class PythonModuleAdvisor(Advisor):
    def parse_response(self, raw, request_bytes):
        text,usage=self.decode_response(raw,request_bytes)
        if self.config.get("generation_policy")=="complete_module_v3":
            # Check completeness without repairing or appending model code.
            normalized=text.strip()
            if normalized.startswith("```"):
                fenced=re.fullmatch(r"```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```",normalized,flags=re.IGNORECASE|re.DOTALL)
                if fenced:normalized=fenced.group(1).strip()
            if not normalized.endswith("# END_GENERATED_MODULE"):
                raise ValueError("complete source must end with # END_GENERATED_MODULE")
        return python_bundle(text),usage
