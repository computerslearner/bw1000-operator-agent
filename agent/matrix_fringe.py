"""Fourth frozen M04 comparison: retain full tiles, specialize the singleton fringe."""
import argparse
from pathlib import Path

from agent.matrix_paths import DIRECT, run
from optimization.matrix_exploration import partition

FRINGE = """for ko in T.serial(steps):
    a = T.alloc_fragment((bm,bk),"float16")
    b = T.alloc_fragment((bk,bn),"float16")
    for u,v in T.Parallel(bm,bk):
        a[u,v] = A[T.if_then_else(by < m//bm,by*bm+u,m-1),ko*bk+v]
    for u,v in T.Parallel(bk,bn):
        b[u,v] = B[ko*bk+u,T.if_then_else(bx < n//bn,bx*bn+v,n-1)]
    T.gemm(a,b,acc)"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("release",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    body = partition((257,1025,513),(32,64,16,128),DIRECT,FRINGE)
    run(args.release.resolve(),args.out.resolve(),paths={"singleton":body},entrypoint=Path(__file__))
