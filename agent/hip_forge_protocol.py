"""Pre-registered Qwen development cohort. Private samples stay on the execution host."""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import time

from agent.hip_forge_generation import digest
from agent.hip_forge_usage import MODES, TokenAccount, panel_limit
from agent.hip_forge_runtime import read, require, sha
from agent.hip_forge_schedule import Limits, StopBudget, round_limit
from optimization.hip_multishape import partition_task_shapes
from optimization.shape_registry import task_shapes
from runner.contract import ROOT
from scripts.hip_v7_qwen_baseline import MODEL


CONFIG = ROOT / "configs/hip_forge_q07.json"


class BudgetExpired(BaseException):
    """Hard stop must not be caught as a retryable network or candidate failure."""


def cohort():
    config = read(CONFIG)
    require(config["model"] == MODEL and config["temperature"] == 0.2
            and config["generation"] == "body" and config["completion_limit"] == 4096
            and config["prefix"] == 8 and config["separation"] in ("development_only","checkpoint_d"),
            "changed model or cohort")
    require(len(config["tasks"]) == 10 and len(set(config["core"])) == 4
            and set(config["core"]) < set(config["tasks"]), "changed panel")
    order = config["arm_order"]
    require(len(order) == 3 and all(sorted(row) == ["F", "K", "M"] for row in order)
            and all(len(set(col)) == 3 for col in zip(*order)), "unbalanced order")
    public = CONFIG.with_name("hip_forge_public_panel.json")
    if public.is_file():
        from scripts.hip_forge_extension import public_contracts
        extension = read(public)
        require(set(extension) == set(public_contracts()) and not set(extension).intersection(config["tasks"]),
                "independent public panel only")
        config["tasks"].update(extension)
    return config


def private_draws(config, path):
    require(path.is_file() and not path.is_symlink() and not path.stat().st_mode & 0o077
            and sha(path) == config["sampling_sha256"], "private sample file unavailable or changed")
    data = read(path)
    draws = data["draws"]
    require(data["protocol"] == config["protocol"] and len(draws) == len(set(draws)) == 3
            and all(type(d) is int and 0 < d < 2**31 for d in draws), "invalid samples")
    return draws


def arms(config, task, index):
    require(task in config["tasks"] and type(index) is int and 0 <= index < 3, "invalid cohort member")
    return list(config["arm_order"][index]) if task in config["core"] else ["M"]


def allowances(config, task, *, groups=None, mainline=False):
    if groups is None:
        groups = partition_task_shapes(task, task_shapes(task))
    require(groups and all(groups.values()), "empty initial grouping")
    bands = config["bands"]
    group_band = min(map(int,bands), key=lambda k: abs(k-len(groups)))
    band = bands[str(group_band)]
    # Existing bands are calibrated on the public panel. Scale only shape-dependent costs.
    from optimization.shape_registry import load_shape_spec
    scale = sum(map(len,groups.values())) / len(load_shape_spec()["tasks"][0]["shapes"])
    cap = round_limit(len(groups))
    # The 8K reasoning channel can exceed the old 300s timeout. Move time, never add it.
    # Same split for On, Off and selective, including a shared C0 across arms.
    transfer = max(0, 600 + 120 - band["origin_seconds"]) if mainline else 0
    limit = Limits(cap, band["requests"], band["tokens"],
                   cap * band["round_seconds"] + math.ceil(band["final_seconds"]*scale) - transfer,
                   math.ceil(band["final_seconds"]*scale), band["round_seconds"],
                   math.ceil(band["shape_windows"]*scale), math.ceil(band["builds"]*scale))
    return {"config": digest(config), "groups": len(groups), "search": asdict(limit),
            "generation": {"requests": config["origin_requests"], "tokens": config["origin_tokens"],
                           "seconds": band["origin_seconds"] + transfer}}


def stem(task, index):
    return f"{task}-d{index}-"


def plan(args, root=ROOT):
    """Only designated devices, sealed samples, initial receipts and the registered order."""
    config = cohort()
    key, index = args["task"], args["index"]
    order = arms(config, key, index)
    placement = config["tasks"][key]
    run = root.parent
    samples = private_draws(config, run.parent / "q07-protocol/draws.json")
    mode, arm = args["experiment"], args.get("arm")
    thinking = args.get("thinking")
    require(thinking is None or thinking in MODES, "invalid thinking setting")
    require(args.get("seed") is None and args["mode"] == "body" and args["max_tokens"] == panel_limit(thinking,arm)
            and args["card"] == placement["card"] and mode in ("search", "generation")
            and Path(args["safety"]).resolve() == (run.parent / placement["safety"]).resolve(),
            "unregistered setup")
    panel = run / "observations/q07"
    prefix = stem(key, index)
    origin = panel / (prefix + "origin")
    planner = args.get("planner")
    pin = args.get("paired_origin_sha256")
    if pin is not None:
        require(mode == "search" and arm == "M2" and planner == "hw_bottleneck" and thinking == "off"
                and args.get("start"), "cross-deployment confirmation is a developer control only")
        origin = Path(args["start"]).resolve()
        require(origin.parents[2].parent == run.parent and origin.parents[2] != run
                and origin == origin.parents[2]/"observations/q07"/(prefix+"origin")
                and sha(origin/"result.json") == pin, "unbound or foreign generation")
    mainline = mode == "search" and arm in ("M","K","F","S") and (thinking or planner)
    if mainline:
        require(planner == "hw_bottleneck" and thinking and not args["profile_initial"],
                "mainline requires hardware planning and explicit thinking")
    else:
        require(planner is None or (planner in ("m2", "hw_bottleneck") and mode == "search" and arm == "M2"),
                "invalid comparison planner")
    if mode == "generation":
        require(not arm and not args.get("start") and args["profile_initial"], "invalid generation")
        expected = panel / (prefix + "origin-" + thinking) if thinking in ("on","selective") else origin
    elif mainline:
        origin_mode = args.get("origin_thinking") or thinking
        require(origin_mode in MODES,"invalid origin mode")
        if origin_mode != "off":
            origin = panel / (prefix + "origin-" + origin_mode)
        require(args.get("start") and Path(args["start"]).resolve() == origin, "not this draw")
        result = read(origin / "result.json")
        ctx = result["context"]
        p0 = result["initial"]["origin"]
        require(ctx["task_key"] == key and ctx["index"] == index and ctx["seed"] == samples[index]
                and ctx["pci"] == placement["pci"] and ctx["cohort"] == digest(config) and "arm" not in ctx
                and ctx["commit"] == args["commit"] and ctx["thinking"] == origin_mode and result["within_budget"]
                and ctx.get("model_profile") == args.get("model_profile") and p0 in ("B","C0")
                and (p0=="C0") == result["initial"]["autonomous"], "unverified start")
        args = dict(args,p0=p0,origin_thinking=origin_mode,c0_separation=True)
        expected = panel / (prefix + arm + "-" + thinking)
    elif planner:
        # Explicit paired mode: one local autonomous draw for both planners, also on unseen tasks.
        require(not args["profile_initial"] and args.get("start") and Path(args["start"]).resolve() == origin,
                "planner comparison requires this deployment's shared draw")
        result = read(origin / "result.json")
        ctx = result["context"]
        require(ctx["task_key"] == key and ctx["index"] == index and ctx["seed"] == samples[index]
                and ctx["pci"] == placement["pci"] and ctx["cohort"] == digest(config) and "arm" not in ctx
                and (ctx["commit"] == args["commit"] if pin is None else
                     ctx["commit"] != args["commit"] and result.get("formal_performance_eligible") is False)
                and result["within_budget"]
                and result["initial"]["autonomous"] and result["initial"]["origin"] == "C0",
                "incompatible paired draw")
        if thinking:
            require(ctx.get("thinking") == "off" and thinking != "selective" and (planner != "m2" or thinking == "off"),
                    "pilot needs the shared off origin and M2 off")
        expected = panel / (prefix + ("HW-on" if thinking == "on" else
                                     "HW" if planner == "hw_bottleneck" else "M2"))
    elif arm == "M2":
        # Only the original body-scaffold draw is shared. No previous search arm is opened.
        source = run.parent / "cohort-015d34298/observations/q07" / (prefix + "origin")
        require(key in config["core"] and not args["profile_initial"] and args.get("start")
                and Path(args["start"]).resolve() == source and source != origin,
                "M2 requires an independent panel and the corresponding original draw")
        result = read(source / "result.json")
        ctx = result["context"]
        require(ctx["task_key"] == key and ctx["index"] == index and ctx["seed"] == samples[index]
                and ctx["pci"] == placement["pci"] and ctx["cohort"] == digest(config) and "arm" not in ctx
                and result["within_budget"] and result["initial"]["autonomous"]
                and result["initial"]["origin"] == "C0", "incompatible M2 draw")
        expected = panel / (prefix + arm)
    else:
        require(arm in order and not args["profile_initial"] and args.get("start")
                and Path(args["start"]).resolve() == origin, "unregistered arm or baseline")
        expected = panel / (prefix + arm)
        for member in ["origin", *order[:order.index(arm)]]:
            other = panel / (prefix + member)
            result = read(other / "result.json")
            ctx = result["context"]
            require(ctx["commit"] == args["commit"] and ctx["task_key"] == key
                    and ctx["seed"] == samples[index] and ctx["pci"] == placement["pci"]
                    and ctx["cohort"] == digest(config) and ctx.get("arm", "origin") == member
                    and result["within_budget"], "incomplete preceding arm")
    require(Path(args["out"]).resolve() == expected, "duplicate or foreign trajectory")
    return {**args, "seed": samples[index], "cohort": digest(config), "pci": placement["pci"],
            "allowances": allowances(config, key, mainline=bool(thinking and arm!="M2"))}


class ChargedGenerator(TokenAccount):
    """Bound the initial calls separately from optimization. Reserve time for a verified return."""
    def __init__(self, transport, bounds, begin, clock=time.monotonic):
        self.inner, self.bounds, self.begin, self.clock = transport, bounds, begin, clock
        self.requests = self.tokens = 0
        mode = getattr(transport, "thinking", None)
        self.init_tokens(mode if mode in MODES else None)

    def invoke(self, **kwargs):
        from agent.hip_forge_model import FormatError, correction
        try:
            return self._once(**kwargs)
        except FormatError:
            repair = correction(kwargs["receipt_dir"])
            if self.thinking == "on":
                repair["max_tokens"] = panel_limit("on", None)
            return self._once(**{**kwargs, **repair})

    def _once(self, **kwargs):
        payload = json.dumps(kwargs["user_payload"], ensure_ascii=False, sort_keys=True)
        worst = len(payload.encode()) + len(kwargs["system_prompt"].encode()) + 512 + kwargs["max_tokens"]
        if self.thinking is not None:
            worst = kwargs["max_tokens"]
        elapsed = self.clock() - self.begin
        remaining = self.bounds["seconds"] - elapsed
        if (self.unknown or self.requests >= self.bounds["requests"]
                or self.charged_tokens + worst > self.bounds["tokens"] or remaining <= 150):
            raise StopBudget("origin reserve")
        if (self.thinking == "selective" and kwargs["role"] in ("gen_coder","gen_debugger")
                and getattr(getattr(self.inner,"profile",None),"thinking_channel","vllm") in ("vllm","dashscope")):
            from agent.hip_forge_usage import generation_reserve
            reserve = generation_reserve(self.bounds["seconds"],round(elapsed,3),self.requests==0)
            if reserve["reasoning_cap"] < 512:
                raise StopBudget("insufficient generation repair time")
            kwargs["generation_plan"] = reserve
        self.inner.timeout_s = min(self.inner.timeout_s, remaining - 120)
        self.requests += 1
        try:
            return self.inner.invoke(**kwargs)
        finally:
            path = kwargs["receipt_dir"] / "request-state.json"
            row = read(path) if path.is_file() else {}
            self.charge(row)

    def accounting(self):
        return {**self.token_snapshot(), "requests": self.requests, "tokens": self.tokens, "unknown_usage": self.unknown}


def within_budget(plan, usage, duration):
    if usage["unknown_usage"] or not 0 <= duration <= plan["seconds"]:
        return False
    if usage.get("thinking") in MODES:
        usage = {**usage, "tokens": usage["charged_tokens"]}
    return all(type(usage.get(k)) is int and 0 <= usage[k] <= plan[k]
               for k in ("requests", "tokens", "builds", "shape_windows") if k in plan)
