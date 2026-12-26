"""Static resources of the exact exported ReduceSum kernel, separate from profile counters."""
import base64
import hashlib
import math
from pathlib import Path
import re
import subprocess


READELF = Path("/opt/dtk/llvm/bin/llvm-readelf")
FIELDS = ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count",
          "private_segment_fixed_size", "group_segment_fixed_size", "wavefront_size")


def parse_notes(text, symbol, arch):
    """Only accept one metadata record for the requested kernel and architecture."""
    target = re.findall(r"amdhsa\.target:.*?--(gfx[0-9a-f]+)\b", text)
    if target != [arch.split(":")[0]]:
        raise ValueError("unexpected code object target")
    rows = re.split(r"(?m)^  - ", text)[1:]
    matches = [row for row in rows if re.findall(r"(?m)^    \.name:[ \t]+(\S+)", row) == [symbol]]
    if len(matches) != 1:
        raise ValueError("missing or ambiguous kernel metadata")
    fields = {}
    for field in FIELDS:
        values = re.findall(r"(?m)^    \." + field + r":[ \t]+(\d+)[ \t]*$", matches[0])
        if len(values) != 1:
            raise ValueError("invalid code object field: " + field)
        fields[field] = int(values[0])
    return fields


def compiled_resources(case, hardware):
    graph = case["graph"]
    call, = graph["calls"]
    binary = base64.b64decode(graph["binaries"][call["binary"]], validate=True)
    result = {"code_sha256": hashlib.sha256(binary).hexdigest(),
              "blocks": math.prod(call["grid"]), "threads": math.prod(call["block"]),
              "dynamic_lds_bytes": call["shared"]}
    if not READELF.is_file():
        return dict(result, metadata="unavailable")
    notes = subprocess.run([str(READELF), "--notes", "-"], input=binary, capture_output=True,
                           check=True, timeout=10).stdout.decode()
    fields = parse_notes(notes, call["symbol"], hardware["arch"])
    wave = fields["wavefront_size"]
    if wave != hardware["wavefront_size"] or wave <= 0:
        raise ValueError("wave size mismatch")
    lds = fields["group_segment_fixed_size"] + call["shared"]
    waves = math.ceil(result["threads"] / wave)
    # Bounds from threads and LDS only. Allocation granularity and other limits are unknown.
    bound = hardware["max_threads_per_compute_unit"] // (waves * wave)
    if lds:
        bound = min(bound, hardware["shared_memory_per_compute_unit_bytes"] // lds)
    return {**result, **fields, "waves_per_block": waves, "thread_lds_block_upper_bound_per_cu": bound,
            "mean_grid_waves_per_cu": round(result["blocks"] * waves / hardware["compute_units"], 3)}
