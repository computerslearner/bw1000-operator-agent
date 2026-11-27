"""Reviewed template plans, distinct strategy budgets and validated model actions."""
import copy
import hashlib
from pathlib import Path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Registry:
    def __init__(self, config, root):
        self.root = Path(root).resolve()
        self.config = copy.deepcopy(config)
        if config.get("schema_version") != "agent-search-v1":
            raise ValueError("unsupported registry version")
        self.baseline = config["baseline_id"]
        self.strategies = copy.deepcopy(config["strategies"])
        for name, strategy in self.strategies.items():
            if type(strategy["max_attempts"]) is not int or strategy["max_attempts"] < 1:
                raise ValueError("positive per-strategy budget required")
            if any(s not in self.strategies for s in strategy["fallback"]):
                raise ValueError("unknown fallback strategy")
        self.candidates, identities = {}, set()
        for raw in config["candidates"]:
            item = copy.deepcopy(raw)
            if item["id"] in self.candidates or item["strategy"] not in self.strategies:
                raise ValueError("duplicate candidate or unregistered strategy")
            path = (self.root / item["source"]).resolve()
            if not path.is_relative_to(self.root / "kernels/hcu") or path.suffix != ".py" or not path.is_file():
                raise ValueError("only reviewed sources inside kernels/hcu may execute")
            if set(item["plan"]) != {"block", "threads"} or any(
                    type(v) is not int or v < 1 for v in item["plan"].values()):
                raise ValueError("block and threads must be positive integers")
            if item["plan"]["block"] > 65536 or item["plan"]["threads"] > 1024:
                raise ValueError("resource bound exceeded")
            item["source_sha256"] = sha256(path)
            key = (item["source_sha256"], tuple(sorted(item["plan"].items())))
            if key in identities:
                raise ValueError("duplicate source and complete plan")
            identities.add(key)
            parent = item["parent_id"]
            if parent is None:
                if item["id"] != self.baseline:
                    raise ValueError("only the baseline has no parent")
            else:
                if parent not in self.candidates:
                    raise ValueError("parents must precede children; cycles are forbidden")
                old = self.candidates[parent]
                changes = [k for k in item["plan"] if item["plan"][k] != old["plan"][k]]
                if item["source_sha256"] != old["source_sha256"]:
                    changes.append("source")
                if len(changes) != 1 or (changes[0] != item["single_factor"] and
                                        not (changes == ["source"] and item["single_factor"] == "loading_path")):
                    raise ValueError("each registry edge must change exactly its declared factor")
            self.candidates[item["id"]] = item
        if not self.candidates or next(iter(self.candidates)) != self.baseline:
            raise ValueError("baseline must be the first candidate")

    def verify_source(self, candidate_id):
        item = self.candidates[candidate_id]
        if sha256(self.root / item["source"]) != item["source_sha256"]:
            raise ValueError("registered source changed during search")

    def available(self, history):
        tried = {r["candidate_id"] for r in history}
        correct = {r["candidate_id"] for r in history if r.get("correct")}
        return [key for key, c in self.candidates.items() if key not in tried and
                (c["parent_id"] is None or c["parent_id"] in correct)]


def validate_decision(decision, allowed, tested, evidence_ids, profile_allowed):
    if not isinstance(decision, dict) or decision.get("action") not in ("evaluate", "profile", "stop"):
        raise ValueError("action must be evaluate, profile or stop")
    if not isinstance(decision.get("reason"), str) or not decision["reason"].strip():
        raise ValueError("a reason is required")
    action = decision["action"]
    fields = {"action", "reason"}
    if action == "evaluate":
        fields |= {"candidate_id", "hypotheses", "expected_observation", "falsification", "uncertainty"}
        if decision.get("candidate_id") not in allowed:
            raise ValueError("candidate is repeated, unavailable or outside the registry")
        hypotheses = decision.get("hypotheses")
        if not isinstance(hypotheses, list) or not hypotheses:
            raise ValueError("a falsifiable hypothesis is required")
        for hypothesis in hypotheses:
            if (not isinstance(hypothesis, dict) or not isinstance(hypothesis.get("evidence"), list)
                    or any(not isinstance(hypothesis.get(k),str) or not hypothesis[k].strip()
                           for k in ("claim","alternative"))
                    or any(not isinstance(e, str) or e not in evidence_ids for e in hypothesis["evidence"])):
                raise ValueError("hypotheses must cite known evidence and include an alternative")
        if any(not isinstance(decision.get(k), str) or not decision[k].strip()
               for k in ("expected_observation", "falsification", "uncertainty")):
            raise ValueError("expectation, falsification and uncertainty must be explicit")
    elif action == "profile":
        fields |= {"candidate_id", "shape_id"}
        if not profile_allowed or decision.get("candidate_id") not in tested or decision.get("shape_id") not in ("R05", "R06", "R07"):
            raise ValueError("profile requires a tested correct candidate and remaining budget")
    if set(decision) != fields:
        raise ValueError("decision has missing or unexpected fields; code/commands are not accepted")
    return decision
