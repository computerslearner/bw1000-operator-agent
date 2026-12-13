"""Run a bounded source campaign for one shape in a deployed engineering release."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from agent import source_campaign as campaign
from agent.source_scoring import bound, receipt
from optimization.mechanism_trial import freeze
from optimization.operator_release import MANIFEST
from runner.contract import ROOT

DEFAULT_LIMITS = {"model": 2, "patch": 2, "profile": 1, "pair": 8, "wall": 1800}


def start(identifier, task, shape, *, release=MANIFEST, limits=None, profile=None, comparison_profile=None, hardware_snapshot=None):
    from agent.release_targets import targets
    catalog = targets(Path(release))["tasks"][task]
    key = "x".join(map(str, shape))
    row = next((r for r in catalog["targets"] if "x".join(map(str, r["shape"])) == key), None)
    if row is None or row["campaign_shape_id"] is None or catalog["engineering_evaluation"] is None:
        raise ValueError("shape has no deployed source experiment entry")
    baseline = bound(catalog["engineering_evaluation"])
    start_kwargs = dict(identifier=identifier, baseline=baseline, mode="F3", profile=profile,
        comparison_profile=comparison_profile, target_shape=row["campaign_shape_id"],
        operator_skill=True, library_feedback=True, repair_feedback="v2",
        hardware_snapshot=hardware_snapshot,
        limits={**DEFAULT_LIMITS, **(limits or {})}, canonical_context=True,
        focus="Optimize this engineering shape against its editable parent and the measured released backend. "
              "Use the failure or measured trial to revise the next hypothesis, or explain why stopping is justified.")
    if hardware_snapshot is not None:
        start_kwargs["target_speedup"] = 1.5
    state = campaign.start(**start_kwargs)
    freeze(campaign.location(identifier) / "entry.json", {
        "release": receipt(Path(release).resolve()), "task": task, "shape": shape,
        "baseline": catalog["engineering_evaluation"], "published_backend": row["backend"]})
    return state


def resume(identifier):
    from optimization.jobs import device_slot
    from optimization.study_runtime import model_slot
    from runner.device_pool import scan, choose
    folder = campaign.location(identifier)
    entry = campaign.record(folder / "entry.json")
    bound(entry["release"])
    baseline = campaign.record(bound(entry["baseline"]))
    pci = baseline["device"]["pci_bus_id"]
    state = campaign.record(folder / "campaign.json")
    deadline = time.monotonic() + campaign.remaining(state)
    config = campaign.record(campaign.checked(state["spec"]["config"]))
    admission_path = folder / "shared-admission.json"
    if admission_path.exists():
        admission = campaign.record(admission_path)
        if (admission["id"] != identifier or admission["config"] != state["spec"]["config"]
                or admission["policy"] != "one_request_when_no_waiters"):
            raise ValueError("shared model admission differs from the campaign")
    else:
        admission = {"id": identifier, "config": state["spec"]["config"],
                     "policy": "one_request_when_no_waiters", "first_model_call": state["used"]["model"] + 1}
        freeze(admission_path, admission)

    @contextmanager
    def device_turn():
        mapping = campaign.record(ROOT / "env/device_mapping.json")["devices"]
        lock = ROOT / "results/source_optimization" / (".card-" + pci.replace(":", "_") + ".lock")
        with device_slot(lock, wait_seconds=min(900, max(.1, deadline - time.monotonic()))):
            rows = scan(mapping)
            path = folder / "admission" / (str(time.time_ns()) + ".json")
            path.parent.mkdir(exist_ok=True)
            from runner.process import save
            save(path, rows)
            try:
                choose([r if r["pci_bus_id"] == pci else {**r, "samples": []} for r in rows],
                       min_free_bytes=8 * 2**30, max_busy=10)
            except ValueError as error:
                raise RuntimeError("HCU reviewed-job slot is busy") from error
            yield

    return campaign.resume(identifier, device_turn=device_turn,
        model_turn=lambda: model_slot(ROOT / "results/source_optimization", config, deadline, "search",
                                     admission_policy=admission["policy"],
                                     campaign=str(folder / "campaign.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    new = commands.add_parser("start")
    new.add_argument("id")
    new.add_argument("--task", required=True)
    new.add_argument("--shape", required=True, help="geometry in the released axis order, for example 521x253")
    new.add_argument("--release", type=Path, default=MANIFEST)
    new.add_argument("--profile", type=Path)
    new.add_argument("--comparison-profile", type=Path)
    new.add_argument("--hardware-snapshot", type=Path)
    for name, default in DEFAULT_LIMITS.items():
        new.add_argument("--profile-budget" if name == "profile" else "--" + name, dest="limit_" + name,
                         type=int, default=default)
    for op in ("show", "resume"):
        commands.add_parser(op).add_argument("id")
    parser.add_argument("--bound-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.operation == "show":
        state = campaign.record(campaign.location(args.id) / "campaign.json")
    else:
        if args.operation == "start":
            shape = [int(n) for n in args.shape.split("x")]
            start(args.id, args.task, shape, release=args.release, profile=args.profile,
                  comparison_profile=args.comparison_profile,
                  hardware_snapshot=args.hardware_snapshot,
                  limits={k: getattr(args, "limit_" + k) for k in campaign.LIMITS})
        if not args.bound_worker:
            from runner.device_pool import MASKS, binding_environment
            entry = campaign.record(campaign.location(args.id) / "entry.json")
            base = campaign.record(bound(entry["baseline"]))
            inventory_environment = {k: v for k, v in os.environ.items() if k not in MASKS}
            inventory_code = ("import json\nfrom runner.device_pool import enumerate_hip\n"
                              "print(json.dumps(enumerate_hip()))")
            mapping = json.loads(subprocess.check_output(
                [sys.executable, "-c", inventory_code], env=inventory_environment, text=True))
            if mapping != campaign.record(ROOT / "env/device_mapping.json")["devices"]:
                raise ValueError("physical device mapping changed")
            card = next(r for r in mapping if r["pci_bus_id"] == base["device"]["pci_bus_id"])
            result = subprocess.run([sys.executable, "-m", "agent.engineering_campaign", "--bound-worker",
                                     "resume", args.id], env=binding_environment(card))
            return result.returncode
        state = resume(args.id)
    print(json.dumps(campaign.summary(state), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
