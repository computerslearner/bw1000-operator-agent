"""Freeze registered measured regressions and compare them with a fresh same-card control."""
import hashlib
import json
from pathlib import Path

from runner.contract import ROOT


REGISTERED = {
    "op05-d07-original": ("layernorm04", "e0cf6b9fc171cf21dcc74a3c5aa3e514fba26702edc35469c958f7e7bda24176", "c3d72ef301c7642ca2224ba01badff8181c41ff73da08299e4fbebe7f476b2b8"),
    "op07-d05-scalar": (
        "matmul_bias_silu04",
        "15158be037302a90851326da67c109b654fe3bc1533971c1760088a81fb8af84",
        "3162210959f1373842cdc230def4fea8be429d0db352c412d531beee9ce83025",
    )
}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def verified(path, sha):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("historical receipt digest mismatch")
    return json.loads(raw)


CATALOGS = {
    "op05-d07-two-wave": ("depth03/catalog-two-wave.json", "808fa5e96d49698e3c15e5d990348143172eee11c2529c6cc54940fefbf06c26"),
    "op05-d07-measured": ("depth03/catalog.json", "588b4aa4f3cda0fdfbcdd818261b4e439871954b4b74fa7c26e116da628bf876"),
}


def records(history):
    """Read both the original single-screen campaign format and a frozen catalog."""
    return history["records"] if "records" in history else [history]


def load_registered(identifier):
    directory = ROOT / "results/engineering/operator_skills"
    if identifier in CATALOGS:
        filename, digest = CATALOGS[identifier]
        catalog = verified(directory / filename, digest)
        return {"id": identifier, "catalog_sha256": digest, "records": catalog["records"]}
    folder, feedback_sha, replay_sha = REGISTERED[identifier]
    packet = verified(directory / folder / "feedback.json", feedback_sha)
    replay = verified(directory / folder / "result.json", replay_sha)
    return {"id": identifier, "packet": packet, "conditions": replay["conditions"], "replay_sha256": replay_sha}


def freeze(identifier, baseline, target, mode):
    if mode == "F0" or identifier not in {*REGISTERED, *CATALOGS, "auto"}:
        raise ValueError("a registered historical regression and timing-enabled mode are required")
    if identifier == "auto":
        matches = {}
        for name in (*CATALOGS, *REGISTERED):
            for entry in records(load_registered(name)):
                packet, conditions = entry["packet"], entry["conditions"]
                if compatible(packet, conditions, baseline, target):
                    validate(packet, conditions, baseline, target)
                    matches.setdefault(packet["sha256"], {"packet": packet, "conditions": conditions})
        return {"id": identifier, "catalog_sha256": fingerprint(sorted(matches)), "records": list(matches.values())}
    history = load_registered(identifier)
    for entry in records(history):
        validate(entry["packet"], entry["conditions"], baseline, target)
    return history


def compatible(packet, conditions, baseline, target):
    observation = packet["observation"]
    return (observation["parent"] == baseline["source_candidate_id"]
            and observation["task"] == baseline["task_key"]
            and observation["numeric_profile"] == baseline["numeric_profile"]
            and observation["pci"] == baseline["device"]["pci_bus_id"]
            and observation["target"] == target and conditions["task_hash"] == baseline["task_hash"])


def validate(packet, conditions, baseline, target):
    observation = packet["observation"]
    if (fingerprint(observation) != packet["sha256"]
            or fingerprint(conditions) != observation["conditions_sha256"]
            or not compatible(packet, conditions, baseline, target)):
        raise ValueError("historical regression belongs to a different baseline, target or device")


def reusable(history, control, evaluation, parent, child, target, calibration, protocol):
    """Return a prior screen receipt only when the isolated complete call remains comparable."""
    if "records" in history:
        key = target["key"]
        case = child.get("cases", {}).get(key)
        if case is None:
            return None
        graph = fingerprint(case)
        for entry in history["records"]:
            if entry["conditions"]["child_case"] == graph:
                match = reusable(entry, control, evaluation, parent, child, target, calibration, protocol)
                if match:
                    return {**match, "catalog_sha256": history["catalog_sha256"]}
        return None
    if not calibration["stable"] or history["packet"]["observation"]["measurement"]["required_gain"] != calibration["min_gain"]:
        return None
    observation = history["packet"]["observation"]
    expected = history["conditions"]
    simple = ("task_key", "task_hash", "numeric_profile", "spec_version", "tolerance_record", "environment_id",
              "toolchain", "runtime", "scoring_image", "scorer_memory", "cpu_affinity", "runner_hash",
              "execution_backend", "timing_backend", "launch_binding", "timing_protocol_id", "primary_metric",
              "experiment", "schema_version")
    try:
        key = target["key"]
        parent_id = expected["parent_id"]
        pci = expected["pci"]
        if not all(control[k] == expected[k] for k in simple):
            return None
        checks = (
            target == expected["target"],
            control["shape_selection"] == target["shape_id"],
            control["status"] == "diagnostic_measured",
            [v["source_candidate_id"] for v in control["input_reports"]] == [parent_id, parent_id],
            control["plans"] == [parent["plan"], parent["plan"]],
            evaluation["status"] == "provisional_pass" and evaluation["scope_selection"] == "all",
            evaluation["correctness"]["status"] == "provisional_pass",
            evaluation["environment_current"] == expected["toolchain"],
            evaluation["precision_settings"] == expected["precision_settings"],
            evaluation["plan"] == child["plan"],
            evaluation["source_manifest_sha256"] == child["manifest"],
            evaluation["launch_binding"] == expected["launch_binding"],
            evaluation["scoring_image"] == expected["scoring_image"],
            evaluation["inputs"]["manifest_sha256"] == control["inputs"]["manifest_sha256"] == expected["inputs_sha256"],
            evaluation["device"]["pci_bus_id"] == control["device"]["pci_bus_id"] == pci,
            control["device"]["assigned_pci_bus_id"] == control["device_before"]["pci_bus_id"] == control["device_after"]["pci_bus_id"] == pci,
            parent["manifest"] == expected["parent_manifest"],
            [p["plan"] for p in (parent, child)] == expected["plans"],
            [p["image"] for p in (parent, child)] == expected["images"],
            [p["exporter"] for p in (parent, child)] == expected["exporters"],
            fingerprint(parent["cases"][key]) == expected["parent_case"],
            fingerprint(child["cases"][key]) == expected["child_case"],
        )
        if not all(checks):
            return None
        shape, = control["timing"]["shapes"]
        if shape["shape_id"] != target["shape_id"] or shape["shape"] != target["values"]:
            return None
        old = observation["measurement"]["parent_us"]
        for side in ("reference", "candidate"):
            median = shape[side]["wall_group_mean_us"]["median_us"]
            if median <= 0 or max(old / median, median / old) - 1 > protocol["max_relative_iqr"]:
                return None
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    return {"screen_sha256": observation["screen_receipt"], "historical_candidate": observation["measured_candidate"],
            "historical_speedup": observation["measurement"]["speedup"], "case_sha256": expected["child_case"],
            "saved_screen_pairs": 1}
