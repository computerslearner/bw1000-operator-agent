"""Paired normal-call amortized wall timing; compilation stays outside."""
import math
import statistics
import time


def _summary(samples, threshold):
    if any(not math.isfinite(v) or v <= 0 for v in samples):
        raise ValueError("timing samples must be finite and positive")
    median = statistics.median(samples)
    quartiles = statistics.quantiles(samples, n=4, method="inclusive")
    relative_iqr = (quartiles[2] - quartiles[0]) / median
    return {"samples_us": samples, "median_us": median,
            "relative_iqr": relative_iqr, "stable": relative_iqr <= threshold}


def benchmark_pair(reference, candidate, *, synchronize, config,
                   clock_ns=time.perf_counter_ns):
    warmup = config["warmup"]
    iterations = config["iterations_per_group"]
    groups = config["groups"]
    if warmup < 0 or iterations <= 0 or groups < 3:
        raise ValueError("invalid timing repetition policy")
    functions = {"reference": reference, "candidate": candidate}
    for fn in functions.values():
        for _ in range(warmup):
            fn()
        synchronize()
    samples = {name: [] for name in functions}
    orders = []
    for group in range(groups):
        order = (["reference", "candidate"] if group % 2 == 0
                 else ["candidate", "reference"])
        orders.append(order)
        for name in order:
            synchronize()
            start = clock_ns()
            for _ in range(iterations):
                functions[name]()
            synchronize()
            samples[name].append((clock_ns() - start) / iterations / 1000.)
    threshold = config["max_relative_iqr"]
    summaries = {name: _summary(values, threshold) for name, values in samples.items()}
    return {"policy": "normal_call_amortized_wall", "unit": "us",
            "warmup": warmup, "iterations_per_group": iterations, "groups": groups,
            "orders": orders, **summaries,
            "speedup": summaries["reference"]["median_us"] / summaries["candidate"]["median_us"],
            "stable": all(item["stable"] for item in summaries.values()),
            "sample_meaning": "one sample is a group mean per call; not single-call percentiles"}
