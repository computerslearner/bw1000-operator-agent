"""One matched MatMul pilot. Only reasoning and completion budgets differ."""
import argparse
from pathlib import Path

from agent import generation
from agent.generation import read
from agent.matrix_sweep import freeze
from agent.reduce_start import freeze_v2
from agent.source_scoring import bound, receipt
from agent.v2_suite import REPAIR, admitted, finish_generation, service
from runner.contract import report_run_id
from runner.device import verify_assigned_device


def prepare(root):
    root.mkdir(exist_ok=True, parents=True)
    original = generation.CONTRACT_CONFIG
    light = root / "light.json"
    config = read(original)
    config["model"].update(max_tokens=6144, thinking_token_budget=1024, source_output_tokens=4096)
    freeze(light, config)
    plan = root / "plan.json"
    if not plan.exists():
        freeze(plan, dict(task="matmul_v1", target="M04", max_calls=3,
               configs=[receipt(x) for x in (original, light)], runs=[report_run_id() for _ in range(2)],
               code=receipt(Path(__file__)), formal_performance_eligible=False))
    spec = read(plan)
    bound(spec["code"])
    requests = []
    for ref, run in zip(spec["configs"], spec["runs"], strict=True):
        dest = generation.RUNS / run
        if not (dest / "generation.json").exists():
            generation.prepare(spec["task"], run_id=run, config_path=bound(ref))
        state = read(dest / "generation.json")
        if state["task"] != spec["task"] or bound(state["config"]) != bound(ref) or state["id"] != run:
            raise ValueError("generation binding failed")
        requests.append(read(dest / "prepared_request.json"))
    a, b = requests
    if dict(a, max_tokens=6144, thinking_token_budget=1024) != b:
        raise ValueError("unexpected prompt drift")
    return spec


def run_pair(root):
    spec = prepare(root)
    dev = verify_assigned_device()
    freeze(root / "device.json", dev)
    for label, ref, run in zip(("contract", "light"), spec["configs"], spec["runs"], strict=True):
        out = root / label
        (out / "admissions").mkdir(parents=True, exist_ok=True)
        file = generation.RUNS / run / "generation.json"
        if (out / "result.json").exists():
            bound(read(out / "result.json")["generation"])
            continue
        if read(file)["status"] == "awaiting_model":
            with service(bound(ref), run):
                try:
                    generation.resume(run, defer_device=True)
                except ValueError:
                    if read(file)["status"] not in REPAIR:
                        raise
        try:
            finish_generation(out, run, dev["pci_bus_id"])
        except ValueError as error:
            if not str(error).startswith("undelivered generation:"):
                raise
            freeze(out / "result.json", dict(status="failed", generation=receipt(file)))
            continue
        dest = out / "start"
        if not (dest / "baseline.json").exists():
            with admitted(out, dev["pci_bus_id"]):
                freeze_v2(run, dest, spec["task"], prepared=True)
        freeze(out / "result.json", dict(status="ready", generation=receipt(file),
                                        baseline=receipt(dest / "baseline.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--prepare", action="store_true")
    args = cli.parse_args()
    (prepare if args.prepare else run_pair)(args.root.resolve() / "generation")
