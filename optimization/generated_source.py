"""Load a generated source delivery and verify the actual callable in a fresh worker."""
import argparse
import json
from agent.generation import RUNS
from agent.generation_abi_validation import verify_source
from agent.generation_evidence import checked, read, ref, require_delivery
from agent.generation_verified import require_on_handoff
from optimization.candidates import CandidateStore
from runner.contract import report_run_id


def receive(run_id, receipt):
    folder = RUNS / report_run_id(run_id)
    state = read(folder / "generation.json")
    if state.get("origin") != "model" or state.get("status") != "provisional_pass":
        raise ValueError("source handoff requires a passing model trial")
    if receipt != state.get("delivery_receipt") or not receipt:
        raise ValueError("missing or mismatched generation delivery receipt")
    content = read(checked(receipt))
    if content.get("independent_generated_deliverable") is not True:
        raise ValueError("delivery lacks independent generation provenance")
    require_on_handoff(folder, state)
    proof = require_delivery(state)
    candidate = CandidateStore().load(content["candidate"], task_key=state["task"], task_hash=proof["task_hash"])
    if (content["candidate"] != state["candidate"] or content["manifest_sha256"] != candidate.manifest_sha256
            or content["independent_validation"] != state["independent_validation"]
            or content["direct_source"] != proof["references"]["direct_source"]):
        raise ValueError("source identity differs from generation delivery")
    actual = verify_source(run_id)
    if not actual["passed"] or actual["source_hashes"] != candidate.manifest["files"]:
        raise ValueError("post-handoff direct callable validation failed: " + actual["report"])
    return {"task":state["task"], "candidate":candidate.id, "delivery":receipt, "pci":actual["pci"],
            "source_hashes":actual["source_hashes"], "consumer_report":ref(actual["report"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("receipt")
    parser.add_argument("sha256")
    args = parser.parse_args()
    print(json.dumps(receive(args.run_id, {"path":args.receipt, "sha256":args.sha256})))
