"""Request a profile-bound mechanism decision for the BF16 Qwen post-attention RMSNorm."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from agent.advisor import Advisor
from agent.operator_skills import operator_prior
from optimization.mechanism_trial import freeze
from runner.contract import ROOT
from runner.observation import digest

TASK = "qwen2_post_attention_rmsnorm_bf16"
ACTIONS = {
    "keep": "Keep the measured two-launch implementation.",
    "rows2": "Use two independent rows per 256-thread block for the inverse kernel.",
    "rows4": "Use four independent rows per 256-thread block for the inverse kernel.",
    "rows8": "Use eight independent rows per 256-thread block for the inverse kernel.",
    "fuse": "Join inverse and scale into a single block per row, with BF16 rounding before gamma.",
}


SELECT = "Select one implementation for the specified objective, using the supplied profile. Explain the decisive evidence and the test that would refute your choice."
EXPERIMENT = """You have a budget to run one reversible, same-card experiment. Choose the mechanism whose uncertain complete-call cost is most valuable to measure. A proposal authorizes benchmarking only. Verify the dtype, parent launch count and mechanism of any historical observation before transferring it. Stream event spans measured separately cannot be subtracted from whole-call wall time. A one-block-per-row fusion can reread X instead of keeping it in private registers. Consider absolute request coverage for request objectives. Choose keep if all feasible mechanisms are redundant, inapplicable or cannot address the objective. Give a measurable falsifier."""


def request_coverage(full_call_us, calls, request_us):
    if (not math.isfinite(full_call_us) or full_call_us <= 0 or type(calls) is not int
            or calls <= 0 or not math.isfinite(request_us) or request_us <= 0):
        raise ValueError("expected positive module and request times with a positive call count")
    # Serial estimate only: overlap and different call populations require full request timing.
    fraction = min(1.0, calls * full_call_us / request_us)
    return dict(calls=calls, request_us=request_us, serial_share=fraction,
                fraction_needed_for_3pct=1-1/1.03,
                scope_can_reach_gate_estimate=fraction >= 1-1/1.03)


def make_payload(profile, parent, objective):
    shape = profile["shape"]
    if len(shape) != 2 or type(shape[0]) is not int or shape[0] <= 0 or shape[1] != 3584:
        raise ValueError("expected a positive row count and width 3584")
    if hashlib.sha256(parent).hexdigest() != profile["source"]:
        raise ValueError("profile and parent source digest differ")
    timing = profile["visible"]
    for key in ("full_call_us", "inv_stream_span_us", "apply_stream_span_us"):
        if not math.isfinite(timing[key]) or timing[key] <= 0:
            raise ValueError(f"invalid profile timing: {key}")
    if timing["launches"] != 2 or timing["inv_block"] != 256:
        raise ValueError("this action set applies to a two-launch parent with 256 inverse threads")
    return dict(task=TASK, objective=objective, numeric="BF16 inputs and outputs, FP32 sum, epsilon 1e-6. Round to BF16 before gamma.",
                shape=shape, pci=profile["pci"], profile=timing, parent=parent.decode(),
                choices={k:v for k,v in ACTIONS.items() if shape[0] >= 64 or k in ("keep","fuse")}, operator_skill_prior=operator_prior(TASK))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/source_optimization.json")
    parser.add_argument("--objective", choices=["fragment", "request"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--probe", action="store_true", help="choose and measure one reversible candidate in three independent processes")
    parser.add_argument("--covered-calls", type=int)
    parser.add_argument("--request-wall-us", type=float)
    args = parser.parse_args()
    if (args.covered_calls is None) != (args.request_wall_us is None):
        parser.error("provide both --covered-calls and --request-wall-us")
    if args.objective == "request" and args.covered_calls is None:
        parser.error("request objective requires --covered-calls and --request-wall-us")
    payload = make_payload(json.loads(args.profile.read_bytes()), args.parent.read_bytes(), args.objective)
    coverage = None
    if args.covered_calls is not None:
        coverage = request_coverage(payload["profile"]["full_call_us"], args.covered_calls, args.request_wall_us)
        payload["serial_request_estimate"] = coverage
    model = {**json.loads(args.config.read_bytes())["model"], "seed": args.seed}
    schema = {"type":"object", "properties":{"action":{"enum":list(payload["choices"])}, "reason":{"type":"string"},
              "falsifier":{"type":"string"}}, "required":["action","reason","falsifier"], "additionalProperties":False}
    advisor = Advisor(model, system=EXPERIMENT if args.probe else SELECT, response_schema=schema)
    args.out.mkdir(parents=True, exist_ok=True)
    binding = dict(profile=digest(args.profile), parent=digest(args.parent), config=digest(args.config),
           skill=payload["operator_skill_prior"]["sha256"], seed=args.seed, objective=args.objective)
    if args.probe:
        binding["probe_budget"] = 1
    if coverage is not None:
        binding["coverage"] = coverage
    freeze(args.out/"binding.json", binding)
    if args.probe and args.objective == "request" and coverage and not coverage["scope_can_reach_gate_estimate"]:
        freeze(args.out/"scope.json", dict(suggestion="reconsider_coverage", estimate=coverage))
    answer, usage = advisor.propose(payload, args.out, model["timeout_seconds"])
    if answer.get("action") not in payload["choices"]:
        raise ValueError("response outside the Qwen mechanism set")
    freeze(args.out/"decision.json", dict(answer=answer, usage=usage))
    if args.probe and answer["action"] != "keep":
        from agent.qwen_norm_probe import probe
        result = probe(args.profile, answer["action"], args.out/"probe")
        print(json.dumps(result))
    else:
        print(answer["action"])


if __name__ == "__main__":
    main()
