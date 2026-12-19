import unittest

from agent.generation_kernel_checks import kernel_findings


class StrictKernelPreflightTests(unittest.TestCase):
    def test_rejects_parallel_context_manager(self):
        source = """import tilelang.language as T
N=16
@T.prim_func
def kernel(A):
    with T.Parallel(N, N):
        A[i, j] = 0
"""
        rows = kernel_findings(source, "candidate.py", strict=True)
        self.assertEqual([row["kind"] for row in rows], ["parallel_context_manager"])

    def test_rejects_unbound_index(self):
        source = """import tilelang.language as T
N=16
@T.prim_func
def kernel(A):
    for tx in T.Parallel(N):
        A[i, tx] = 0
"""
        rows = kernel_findings(source, "candidate.py", strict=True)
        self.assertEqual([(row["kind"], row["detail"]) for row in rows],
                         [("unbound_parallel_index", "i")])

    def test_rejects_whole_tile_allocation_and_fill_inside_parallel(self):
        source = """import tilelang.language as T
N=16
@T.prim_func
def kernel(A):
    for tx in T.Parallel(N):
        acc = T.alloc_fragment((16,), "float32")
        T.clear(acc)
        A[tx] = 0
"""
        rows = kernel_findings(source, "candidate.py", strict=True)
        self.assertEqual([row["kind"] for row in rows],
                         ["fragment_allocation_inside_parallel", "tile_fill_inside_parallel"])


if __name__ == "__main__":
    unittest.main()
