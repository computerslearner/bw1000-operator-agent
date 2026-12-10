"""Compare compiled BW1000 launch graphs for matching shapes. Takes two exported device-package JSON files."""
import argparse
import json
import math
from pathlib import Path


def describe(package, reference):
    cases = package["cases"]
    if not cases or cases.keys() != reference["cases"].keys():
        raise ValueError("Both packages must cover the same nonempty shape set.")
    result = {}
    for key, case in cases.items():
        previous = reference["cases"][key]
        if case["shape"] != previous["shape"] or case["io"] != previous["io"]:
            raise ValueError(f"Shape or input/output contract differs at {key}.")
        calls = case["graph"]["calls"]
        if not calls:
            raise ValueError(f"Empty launch list at {key}.")
        launches = []
        for call in calls:
            block, grid = call["block"], call["grid"]
            if any(len(dim) != 3 or any(type(n) is not int or n <= 0 for n in dim) for dim in (block, grid)):
                raise ValueError(f"Invalid launch dimensions at {key}.")
            launches.append({"symbol": call["symbol"], "grid": grid, "block": block,
                             "threads_per_block": math.prod(block), "dynamic_shared_bytes": call["shared"]})
        result[key] = {"identical_graph": case["graph"] == previous["graph"], "launches": launches}
    return {"identical_at_every_shape": all(row["identical_graph"] for row in result.values()),
            "shapes": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(describe(json.loads(args.candidate.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))


if __name__ == "__main__":
    main()
