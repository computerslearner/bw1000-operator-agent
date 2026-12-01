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
