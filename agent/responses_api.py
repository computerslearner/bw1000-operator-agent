"""Official Responses API transport for connected workstations and SSH HCU jobs."""
import argparse
import base64
import json
import os
import re
import shlex
import subprocess
import sys
import urllib.error
import urllib.request

ENDPOINT = "https://api.openai.com/v1/responses"
PREFIX = b"HLK_RESPONSES_V1 "
MAX_REQUEST = 1024 * 1024
MAX_RESPONSE = 2 * 1024 * 1024


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request_data(config, system, payload, schema):
    body = {"model": config["name"], "reasoning": {"effort": config["reasoning_effort"]},
            "instructions": system, "input": json.dumps(payload, ensure_ascii=False, allow_nan=False),
            "store": False, "max_output_tokens": config["max_tokens"]}
    if schema and "anyOf" not in schema:
        body["text"] = {"format": {"type": "json_schema", "name": "source", "strict": True, "schema": schema}}
    else:
        body["text"] = {"format": {"type": "json_object"}}
        if schema:
            body["instructions"] += "\nReturn JSON matching this action schema:\n" + json.dumps(schema)
    return body


def post(body, timeout):
    if len(body) > MAX_REQUEST:
        raise ValueError("request exceeds 1 MiB")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise OSError("OPENAI_API_KEY is missing on the model client")
    request = urllib.request.Request(ENDPOINT, data=body, headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + key})
    try:
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE + 1)
    except urllib.error.HTTPError as exc:
        raise OSError(f"OpenAI Responses API HTTP {exc.code}") from None
    if len(raw) > MAX_RESPONSE:
        raise ValueError("oversize Responses API reply")
    return raw


def dispatch(body, timeout):
    if os.environ.get("HLK_RESPONSES_STDIO") != "1":
        return post(body, timeout)
    message = {"timeout": timeout, "body": base64.b64encode(body).decode("ascii")}
    sys.stdout.buffer.write(PREFIX + json.dumps(message).encode() + b"\n")
    sys.stdout.buffer.flush()
    reply = sys.stdin.buffer.readline(4 * MAX_RESPONSE)
    if not reply:
        raise ConnectionError("workstation model transport closed")
    envelope = json.loads(reply)
    if "error" in envelope:
        raise OSError(envelope["error"])
    return base64.b64decode(envelope["response"], validate=True)


def usage(data):
    counts = data.get("usage") or {}
    mapping = {"input_tokens": "prompt_tokens", "output_tokens": "completion_tokens",
               "total_tokens": "total_tokens"}
    result = {name: counts[key] for key, name in mapping.items() if key in counts}
    details = counts.get("output_tokens_details") or {}
    if "reasoning_tokens" in details:
        result["reasoning_tokens"] = details["reasoning_tokens"]
    if any(type(n) is not int or n < 0 for n in result.values()):
        raise ValueError("invalid Responses token usage")
    return result


def parse(data):
    if data.get("status") != "completed":
        raise ValueError("incomplete Responses API result: " + str(data.get("incomplete_details")))
    parts = [part for item in data["output"] if item.get("type") == "message"
             for part in item["content"]]
    if not parts or any(part.get("type") != "output_text" for part in parts):
        raise ValueError("Responses API returned no complete text decision")
    return json.loads("".join(part["text"] for part in parts))


def run(host, module, arguments):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.@-]*", host):
        raise ValueError("expected an SSH host alias")
    cmd = "cd /srv/shaowenjie-storage/hlk && source env/activate.sh && HLK_RESPONSES_STDIO=1 " + shlex.join(
        ["python", "-u", "-m", module, *arguments])
    with subprocess.Popen(["ssh", "-T", "-o", "BatchMode=yes", host, cmd], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        for line in proc.stdout:
            if not line.startswith(PREFIX):
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
                continue
            try:
                msg = json.loads(line[len(PREFIX):])
                body = base64.b64decode(msg["body"], validate=True)
                spec = json.loads(body)
                if spec["model"] != "gpt-6.2-astra" or spec.get("store") is not False:
                    raise ValueError("unexpected model transport request")
                reply = {"response": base64.b64encode(post(body, min(900, msg["timeout"]))).decode("ascii")}
            except (OSError, ValueError, KeyError) as exc:
                reply = {"error": str(exc)}
            proc.stdin.write(json.dumps(reply).encode() + b"\n")
            proc.stdin.flush()
        return proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("module", choices=["agent.generation", "agent.source_campaign"])
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    raise SystemExit(run(args.host, args.module, args.arguments))
