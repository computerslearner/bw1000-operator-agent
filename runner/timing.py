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


def weekly_summary(values):
    values = list(values)
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("timing samples must be finite and positive")
    return {"samples_us": values, "median_us": statistics.median(values),
            "p90_us": sorted(values)[math.ceil(0.9 * len(values)) - 1]}


def benchmark_weekly_pair(reference, candidate, *, synchronize=None,
                          event_factory=None, stream=None, clock_ns=time.perf_counter_ns, progress=None):
    """Fixed weekly-v2.0 protocol: separate Event singles and wall group means."""
    import random
    if synchronize is None or event_factory is None:
        import torch
        synchronize = torch.cuda.synchronize
        event_factory = lambda: torch.cuda.Event(enable_timing=True)
        stream = torch.cuda.current_stream()
    functions = {"reference": reference, "candidate": candidate}
    start_event, end_event = event_factory(), event_factory()
    start_event.record(stream)
    end_event.record(stream)
    end_event.synchronize()
    scheduler = random.Random(17)
    samples, schedule, rounds = [], [], []
    for round_id in range(3):
        round_summary = {"round_id": round_id}
        for metric, count, repeats in (("event_single_us", 50, 1),
                                        ("wall_group_mean_us", 5, 50)):
            for function in functions.values():
                for _ in range(20):
                    function()
                synchronize()
            if progress:
                progress("warmup_complete", round_id=round_id, metric=metric)
            for sample_id in range(count):
                order = list(functions)
                scheduler.shuffle(order)
                schedule.append({"round_id": round_id, "metric": metric,
                                 "sample_id": sample_id, "order": order})
                for name in order:
                    function = functions[name]
                    if metric == "event_single_us":
                        start_event.record(stream)
                        function()
                        end_event.record(stream)
                        end_event.synchronize()
                        total_us = float(start_event.elapsed_time(end_event)) * 1000
                    else:
                        synchronize()
                        start = clock_ns()
                        for _ in range(repeats):
                            function()
                        synchronize()
                        total_us = (clock_ns() - start) / 1000
                    samples.append({"implementation": name, "metric": metric,
                                    "round_id": round_id, "sample_id": sample_id,
                                    "inner_repeats": repeats, "elapsed_us": total_us / repeats,
                                    "group_total_us": total_us if repeats > 1 else None})
            round_summary[metric] = {name: weekly_summary(
                s["elapsed_us"] for s in samples if s["round_id"] == round_id
                and s["metric"] == metric and s["implementation"] == name) for name in functions}
        rounds.append(round_summary)
    summaries = {name: {metric: weekly_summary(
        s["elapsed_us"] for s in samples if s["metric"] == metric and s["implementation"] == name)
        for metric in ("event_single_us", "wall_group_mean_us")} for name in functions}
    return {"timing_protocol_id": "weekly-v2.0-event-wall-3r-50e-5x50w-seed17",
            "primary_metric": "wall_group_mean_us", "scheduling_seed": 17,
            "warmup_per_implementation_per_phase_per_round": 20,
            "event_speedup": summaries["reference"]["event_single_us"]["median_us"] /
                             summaries["candidate"]["event_single_us"]["median_us"],
            "wall_speedup": summaries["reference"]["wall_group_mean_us"]["median_us"] /
                            summaries["candidate"]["wall_group_mean_us"]["median_us"],
            "rounds": rounds, "schedule": schedule, "samples": samples, **summaries}
