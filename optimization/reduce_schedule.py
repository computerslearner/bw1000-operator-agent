"""Validated FP16 load statements with an immutable L04 FP32 addition tree."""
from itertools import chain

# This specific generated source uses 8 adjacent FP16 elements per lane, 8 tiles,
# a left fold within each lane and XOR 64 before XOR 32..1 across the block.
PARENT_SHA = "02fa383bed30efb8a2428eb5d56938dace067d43b0809eadcde71453cdce7da6"
THREADS = {"mirror":128, "half":128, "fold":64}
LOAD = tuple(f"p{i}[j] = x[row, base + {i*1024} + j]" for i in range(8))
ADD = tuple(f'acc[j] += T.Cast("float32", p{i}[j])' for i in range(8))
STATEMENTS = LOAD + ADD
LETTERS = "01234567abcdefgh"


def encode(layout, statements):
    """Reject omissions, duplicate loads, use-before-load and reassociation."""
    if (type(layout) is not str or layout not in THREADS or type(statements) is not list
            or len(statements) != 16 or any(type(s) is not str for s in statements)
            or set(statements) != set(STATEMENTS)):
        raise ValueError("expected each of the 16 load/add statements once")
    code = "".join(LETTERS[STATEMENTS.index(s)] for s in statements)
    if [c for c in code if c.isalpha()] != list(LETTERS[8:]):
        raise ValueError("FP32 additions must follow tile order 0..7")
    if any(code.index(str(i)) > code.index(LETTERS[8+i]) for i in range(8)):
        raise ValueError("read before FP16 load")
    return f"stream_{layout}_{code}"


def decode(name):
    parts = name.split("_")
    if (len(parts) != 3 or len(parts[-1]) != 16 or any(c not in LETTERS for c in parts[-1])):
        raise ValueError("invalid schedule")
    lines = [STATEMENTS[LETTERS.index(c)] for c in parts[-1]]
    if encode(parts[1], lines) != name:
        raise ValueError("noncanonical schedule")
    return parts[1], lines


def fixed(layout, batch):
    if batch not in (1,2,4,8):
        raise ValueError("invalid prefetch group")
    return encode(layout, list(chain.from_iterable(
        LOAD[i:i+batch] + ADD[i:i+batch] for i in range(0,8,batch))))


def emit(name):
    layout, statements = decode(name)
    threads = THREADS[layout]
    halves = 2 if layout == "fold" else 1
    body = "\n".join(f"                    {s}" for s in statements)
    decl = "\n".join(f'            p{i} = T.alloc_local((8,), "float16")' for i in range(8))
    merge = {
        "mirror": """            scratch = T.alloc_shared((128,), "float32")
            scratch[tx] = part[0]
            T.sync_threads()
            val[0] = part[0] + scratch[tx ^ 64]""",
        "half": """            scratch = T.alloc_shared((64,), "float32")
            if tx >= 64:
                scratch[tx - 64] = part[0]
            T.sync_threads()
            val[0] = part[0]
            if tx < 64:
                val[0] += scratch[tx]""",
        "fold": """            val[0] = part[0] + part[1]""",
    }[layout]
    shuffle = "\n".join(f"            val[0] += T.shfl_xor(val[0], {d}, 64)"
                        for d in (32,16,8,4,2,1))
    return f"""
def _stream_l04(M, N):
    @T.prim_func
    def stream(x: T.Tensor((M, N), "float16"), y: T.Tensor((M, 1), "float32")):
        with T.Kernel(M, threads={threads}) as row:
            tx = T.get_thread_binding()
            acc = T.alloc_local((8,), "float32")
            part = T.alloc_local(({halves},), "float32")
            val = T.alloc_local((1,), "float32")
{decl}
            T.clear(part)
            for side in T.unroll({halves}):
                base = tx * 8 + side * 512
                T.clear(acc)
                for j in T.vectorized(8):
{body}
                for k in T.unroll(8):
                    part[side] += acc[k]
{merge}
{shuffle}
            if tx == 0:
                y[row, 0] = val[0]
    return stream

"""
