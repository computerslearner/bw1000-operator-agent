import hashlib
import unittest

from agent.generation_parallel_writes import parallel_write_feedback

SOURCE = """import tilelang.language as T
@T.prim_func
def inner(x):
    for i,j in T.Parallel(32,2):
        acc[i] += x[i,j]
    acc[0] = 0
"""
WARNING = ("[12:34:56] /src/transform/verify_parallel_loop.cc:73: Warning: Data race detected: "
           "\x60acc(i,)\x60is written by multiple threads in loop (j,), Example:\n"
           "  i = 0\n  j = 0\n  j_OTHER_ = 1\n")
CASE = {"case_id":"D07","status":"numeric_fail","first_violation":{"position":[0,0]}}


class ParallelWrites(unittest.TestCase):
    def match(self, source=SOURCE, log=WARNING, rows=None):
        return parallel_write_feedback({"generated.py":source},log,[CASE] if rows is None else rows)

    def test_warning_positions_and_digest(self):
        out=self.match(log=WARNING*2)
        row=out["warnings"][0]
        self.assertEqual((row["occurrences"],row["example"]["j_OTHER_"]),(2,1))
        self.assertEqual([(s["line"],s["loops"]) for s in row["possible_source_writes"]],[(5,[4])])
        self.assertEqual(out["source_sha256"]["generated.py"],hashlib.sha256(SOURCE.encode()).hexdigest())

    def test_no_warning_or_no_public_numeric_failure(self):
        self.assertIsNone(self.match(log=""))
        self.assertIsNone(self.match(rows=[]))
        self.assertIsNone(self.match(rows=[{**CASE,"status":"provisional_pass"}]))

    def test_no_asserted_line_for_other_name_or_scope(self):
        for text in (SOURCE.replace("acc[","out["),SOURCE.replace("T.Parallel","T.serial"),
                     SOURCE.replace("def inner(x):","def inner(x,T):")):
            self.assertEqual(self.match(source=text)["warnings"][0]["possible_source_writes"],[])

    def test_ir_only_warning_retains_evidence(self):
        out=self.match(source="x =")
        self.assertEqual(out["warnings"][0]["compiler_axes"],["j"])
        self.assertFalse(out["warnings"][0]["possible_source_writes"])
