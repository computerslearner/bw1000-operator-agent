import textwrap
import unittest

from agent.generation_source_diagnostics import compiler_feedback, inspect_source


def candidate(body):
    return "import tilelang.language as T\n@T.prim_func\ndef f():\n" + textwrap.indent(textwrap.dedent(body).strip(), "    ") + "\n"


class SourceDiagnostics(unittest.TestCase):
    def test_frame_beyond_initial_excerpt(self):
        src = candidate("s = T.alloc_var('float32')\n" + "\n" * 32 + "s[0] += 1")
        n = len(src.splitlines())
        log = f'  File "/candidate/generated.py", line {n}, in f\nTypeError: \'BufferLoad\' object does not support item assignment'
        report = compiler_feedback({"generated.py": src}, log)
        self.assertEqual([(r["line"], r["origin_line"]) for r in report["matches"]], [(n, 4)])
        self.assertFalse(compiler_feedback({"other.py": src}, log)["matches"])

    def test_only_matching_lowered_operation(self):
        src = candidate("T.clear(x)\nfor i in T.Parallel(10):\n    if i:\n        T.clear(x)\n    T.copy(a,b)")
        error = 'ValueError: Only elementwise operations are allowed inside a parallel loop. name="tl.tileop.fill"'
        self.assertEqual([x["line"] for x in compiler_feedback({"f.py": src}, error)["matches"]], [7])
        self.assertFalse(compiler_feedback({"f.py": src}, "InternalError: no available layout found")["matches"])

    def test_supported_scope_only(self):
        for body in ("s=T.alloc_fragment((1,), 'float32')\ns[0]=1",
                     "s=T.alloc_var('float32')\ns=T.alloc_fragment((1,), 'float32')\ns[0]=1",
                     "s=T.alloc_var('float32')\nif flag:\n    s=T.alloc_fragment((1,), 'float32')\ns[0]=1",
                     "for i in T.Parallel(4):\n    def nested():\n        T.clear(a)",
                     "s=T.alloc_var('float32')\nalias=s\nalias[0]=1",
                     "T=other\nfor i in T.Parallel(4):\n    T.clear(x)"):
            with self.subTest(body=body):
                self.assertFalse(inspect_source("generated.py", candidate(body)))

    def test_unrelated_or_chained_error(self):
        src = candidate("x=T.alloc_var('float32')\nx[0]=0")
        log = 'File "/candidate/generated.py", line 5\nTypeError: \'BufferLoad\' object does not support item assignment\nRuntimeError: unrelated'
        self.assertFalse(compiler_feedback({"generated.py": src}, log)["matches"])

    def test_parallel_context_manager_and_outside_tile(self):
        src = candidate("with T.Parallel(8) as i:\n    T.clear(a)\nT.fill(b, 0)")
        self.assertEqual([(r["origin_line"], r["line"]) for r in inspect_source("f.py", src)], [(4, 5)])

    def test_ellipsis_in_annotation_and_executable_body(self):
        from agent.source_preflight import validate_sources
        def validate(src):
            return validate_sources({"kernel.py":src.encode()}, "kernel.py")
        src = "def build(*dims: tuple[int, ...], block=8, threads=8) -> Callable[..., Any]:\n    return kernel\n"
        self.assertEqual(validate(src)["status"], "passed")
        for replacement in ("...", "return ...", "return f(...)", "return kernel[...]"):
            with self.subTest(body=replacement), self.assertRaisesRegex(ValueError, "omitted"):
                validate(src.replace("return kernel", replacement))

    def test_rejected_source_retained_only_for_complete_whole_module(self):
        import hashlib
        from agent.generation_source_diagnostics import rejected_module_feedback
        src="def build(*axes, block=1, threads=1):\n    return f\n"
        raw={"choices":[{"finish_reason":"stop","message":{"content":src}}]}
        opts={"generation_policy":"contract_source_v6"}
        state={"stage":"generate","attempts":[{"kind":"source"}],"error":"registration error"}
        feedback={}
        rejected_module_feedback(feedback,state,raw,opts)
        self.assertEqual(feedback["rejected_module"]["sha256"],hashlib.sha256(src.encode()).hexdigest())
        self.assertEqual(feedback["rejected_module"]["source"],src)
        for kind,finish in (("point_patch","stop"),("source","length")):
            state["attempts"]=[{"kind":kind}]
            raw["choices"][0]["finish_reason"]=finish
            feedback={}
            rejected_module_feedback(feedback,state,raw,opts)
            self.assertEqual(feedback,{})

    def test_source_admission_standard_host_annotations_and_compile_cache(self):
        from agent.generation_contract import source_bundle
        src = ("from __future__ import annotations\nfrom typing import Any, Callable, Tuple\n"
               "import functools as ft\n@ft.lru_cache(maxsize=None)\n"
               "def build(*axes: int, block=1, threads=1) -> Callable[..., Any]:\n    return kernel\n")
        self.assertEqual(source_bundle(src)["files"][0]["content"],src)
        for text in (src.replace("lru_cache","partial"), src.replace("Tuple","get_type_hints"),
                     src.replace("import functools as ft","from another_project import kernel")):
            with self.subTest(source=text), self.assertRaises(ValueError):
                source_bundle(text)

    def test_postponed_tensor_annotation_requires_compiler_frame_and_error(self):
        src = "from __future__ import annotations\nimport tilelang.language as T\n@T.prim_func\ndef f(x: T.Tensor((1,), 'float32')):\n    x[0] = 0\n"
        frame = 'File "/candidate/generated.py", line 4, in f\n'
        report = compiler_feedback({"generated.py": src}, frame+"TypeError: Forward references must evaluate to types. Got buffer.")
        self.assertEqual([(m["line"], m["origin_line"]) for m in report["matches"]], [(4, 1)])
        self.assertFalse(compiler_feedback({"generated.py": src}, frame+"ValueError: different error")["matches"])
