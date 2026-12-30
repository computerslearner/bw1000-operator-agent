"""One bounded Qwen decision for the long-row development trial."""
from pathlib import Path
import time

from agent import hip_skeleton_agent as agent
from scripts.run_qwen_stability import MODEL, URL, check_scan, digest, read, require, save

OPTIONS = ("late", "striped")
SCHEMA = {"type": "object", "properties": {
    "choice": {"type": "string", "enum": [*OPTIONS, "abstain"]}},
    "required": ["choice"], "additionalProperties": False}


def select(out):
    require(not agent.validate_xgrammar_schema(SCHEMA), "schema")
    out.mkdir()
    transport = agent.OpenAICompatTransport(base_url=URL, model=MODEL, seed=4212, temperature=0,
                                           max_retries=0, timeout_s=180)
    payload = {
        "task": "gfx936 Wave64 last-axis sum binary16 to float, FP32 only, cancellation tests",
        "parent": "4 waves/block, 1 row/wave, aligned uint4 loads, 4 accumulators, "
                  "TwoSum error propagation at all six shuffle levels above 512 columns",
        "observation": "4096 and 8192 columns x2048 rows: 1.51x and 1.49x PyTorch. "
                       "Candidate IQR under 0.5%, older scalar control exceeds 4%. "
                       "1024 columns x4096 rows 2.07x. No relaxation of accuracy.",
        "late": "Same loads, use plain first 3 butterfly stages then TwoSum for last 3. "
                "Saves shuffles, risks early cancellation error.",
        "striped": "8 independent FP32 vertical sums then balanced tree, preserve full wave "
                   "compensation. Higher VGPR, shorter dependency chains, no extra loads.",
        "question": "Pick primary redesign to improve long-row throughput while preserving accuracy."
    }
    start = time.monotonic()
    response = transport.invoke(role="repair_policy", system_prompt="Select one listed strategy "
                                "or abstain. Return JSON only.", user_payload=payload,
                                schema=SCHEMA, receipt_dir=out, max_tokens=1024)
    state = read(out / "request-state.json")
    require(state["model"] == read(out / "response.json")["model"] == MODEL
            and state["base_url"] == URL and state["status"] == "complete"
            and state["finish_reason"] == "stop"
            and state["request_sha256"] == digest(out / "request.json")
            and state["response_sha256"] == digest(out / "response.json"), "policy receipt")
    ans = response.parsed
    require(set(ans) == {"choice"} and ans["choice"] in (*OPTIONS, "abstain"), "invalid choice")
    save(out / "choice.json", {**ans, "model": MODEL, "elapsed": round(time.monotonic()-start, 3),
         **{k: state.get(k) for k in ("request_sha256", "response_sha256",
                                       "prompt_tokens", "completion_tokens")}})
    check_scan(out)


if __name__ == "__main__":
    select(Path("../runs/policy"))
