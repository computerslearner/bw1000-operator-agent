"""Intentional Python-build syntax failure for evaluator validation only."""
def build(n, *, block=256, threads=128):
    return compile("def invalid(:\n", "<deliberate-compile-failure>", "exec")
