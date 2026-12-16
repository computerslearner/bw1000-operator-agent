import unittest
from agent.raw_g0 import inspect_source, digest


class RawHandoff(unittest.TestCase):
    def test_preserve_inline(self):
        data = b"""raise AssertionError("do not import")
def build(*args):
    @T.prim_func
    def op():
        T.alloc_shared((16,), 'float32')
    return op
"""
        row = inspect_source(data)
        self.assertEqual(row["route"], "inline")
        self.assertEqual(row["source_sha256"], digest(data))
        self.assertEqual(row["structure"]["alloc_shared"], 1)

    def test_named_helper(self):
        row = inspect_source(b"""def foo():
    @T.prim_func
    def inner(): pass
    return inner
def build(*args):
    return {1: foo}[1]()
""")
        self.assertEqual(row["route"], "helper")
        self.assertEqual(row["kernels"], ["foo.inner"])

    def test_ambiguous(self):
        with self.assertRaises(ValueError):
            inspect_source(b"def build(): pass\ndef build(): pass")
        self.assertEqual(inspect_source(b"def build(): return other()")["route"], "rewrite_only")
