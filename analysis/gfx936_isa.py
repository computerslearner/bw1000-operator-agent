"""Count static opcodes in exactly the functions referenced by an offline device graph."""
import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess

from agent.source_scoring import bound, receipt
from runner.process import save


def extract(elf, table, symbol):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", symbol):
        raise ValueError("unexpected kernel name")
    section, = re.findall(r"(?m)^\s*\[\s*(\d+)\]\s+\.text\s+PROGBITS\s+([\da-f]+)\s+([\da-f]+)\s+([\da-f]+)", table)
    index, base, start, length = section
    definitions = set(re.findall(r"(?m)^\s*\d+:\s+([\da-f]+)\s+(\d+)\s+FUNC\s+\S+\s+\S+\s+" +
                                 index + r"\s+" + re.escape(symbol) + r"\s*$", table))
    (address, size), = definitions
    relative = int(address, 16)-int(base, 16)
    offset = int(start, 16)+relative
    size = int(size)
    if size <= 0 or relative < 0 or relative+size > int(length, 16) or offset+size > len(elf):
        raise ValueError("symbol outside executable section")
    return elf[offset:offset+size]


def inspect(graph, decoder):
    counts = []
    for call in graph["calls"]:
        binary = base64.b64decode(graph["binaries"][call["binary"]], validate=True)
        table = subprocess.check_output(["/opt/dtk/llvm/bin/llvm-readelf", "-WSsn", "-"], input=binary).decode()
        if not re.search(r"amdhsa.target:.*--gfx936\b", table):
            raise ValueError("different target")
        body = extract(binary, table, call["symbol"])
        text = subprocess.check_output([str(decoder)], input=body, timeout=30).decode()
        opcodes = Counter(line.split()[1] for line in text.splitlines())
        if not opcodes or "s_endpgm" not in opcodes or any(k.startswith(".") for k in opcodes):
            raise ValueError("incomplete disassembly")
        counts.append(dict(symbol=call["symbol"], sha256=hashlib.sha256(body).hexdigest(),
                           opcodes=dict(opcodes), matrix=sum(n for k,n in opcodes.items()
                                                            if "mmac" in k or "mfma" in k)))
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("decoder", type=Path)
    a = parser.parse_args()
    data = json.loads(a.result.read_bytes())
    log = bound(data["log"]).read_bytes().splitlines()
    graphs, = [json.loads(line[7:])["graphs"] for line in log if line.startswith(b"STATIC=")]
    if {key:len(g["calls"]) for key,g in graphs.items()} != data["launches"]:
        raise ValueError("launch count mismatch")
    cases = {key:inspect(g,a.decoder.resolve()) for key,g in graphs.items()}
    output = a.result.with_name("isa.json")
    if output.exists():
        raise ValueError("static audit already recorded")
    save(output, dict(source=receipt(a.result.resolve()), decoder=receipt(a.decoder.resolve()), cases=cases,
                      dynamic_instructions=None, formal_performance_eligible=False))
    print(data["task"], {k:sum(c["matrix"] for c in v) for k,v in cases.items()})
