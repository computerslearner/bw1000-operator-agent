"""Check ownership for col=(slot//group)*lanes*group+lane*group+slot%group."""
import argparse
import json


def column_coverage(columns, lanes, group, slots):
    if min(columns, lanes, group, slots) < 1:
        raise ValueError("columns, lanes, group and slots must be positive")
    hits = [0] * columns
    for lane in range(lanes):
        for slot in range(slots):
            col = (slot // group) * lanes * group + lane * group + slot % group
            if col < columns:
                hits[col] += 1
    missing = [i for i, n in enumerate(hits) if n == 0]
    duplicates = sum(n > 1 for n in hits)
    return dict(columns=columns, lanes=lanes, group=group, slots=slots,
                missing=len(missing), first_missing=missing[:8], duplicated=duplicates,
                complete=not missing and not duplicates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("columns", "lanes", "group", "slots"):
        parser.add_argument(argument, type=int)
    args = parser.parse_args()
    result = column_coverage(**vars(args))
    print(json.dumps(result))
    raise SystemExit(0 if result["complete"] else 1)
