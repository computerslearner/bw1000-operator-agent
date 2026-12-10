"""Bound the complete-source channel to the configured completion budget."""
import hashlib
import re

HEADER = "import torch\n"
FOOTER = "# END_GENERATED_MODULE"
MAX_BODY_LINES = 96
MAX_LINE_BYTES = 125
CHAR = r"[\x20-\x22\x24-\x5f\x61-\x7e]"
NAME = r"[A-Za-z_][A-Za-z0-9_]{0,19}"
SHORT_NAME = r"[A-Za-z_][A-Za-z0-9_]{0,11}"
SPACE = r" {0,1}"
OP = r"(?:=|\+=|-=|\*=|/=|//=|%=)"
INDEX = r"\[" + CHAR + r"{1,24}\]"
KEYWORD = r"(?:import |from |def |with |for |if |elif |else:|return |raise |try:|except |finally:|assert |continue|break|pass|@T\.prim_func)"
LINES = (
    KEYWORD + CHAR + r"{0,68}",
    NAME + SPACE + OP + CHAR + r"{0,60}",
    NAME + INDEX + SPACE + OP + CHAR + r"{0,32}",
    SHORT_NAME + r"(?:, ?" + SHORT_NAME + r"){1,2}" + SPACE + OP + CHAR + r"{0,36}",
    NAME + r": ?" + CHAR + r"{0,60}",
    r"T\." + NAME + r"\(" + CHAR + r"{0,56}",
    NAME + r"\(" + CHAR + r"{0,56}",
    r"[()\[\]{}]" + CHAR + r"{0,68}",
    r"(?:[\"']|[-+]?[0-9])" + CHAR + r"{0,68}",
    NAME + r"(?:" + INDEX + r")?," + CHAR + r"{0,32}",
)

def specification(config):
    reasoning = config.get("thinking_token_budget", 0) if config.get("enable_thinking") else 0
    capacity = config["max_tokens"] - reasoning
    quota = config.get("source_output_tokens", capacity)
    if type(quota) is not int or not 0 < quota <= capacity:
        raise ValueError("bounded source requires a positive source quota within the completion budget")
    if config.get("generation_channel_control") == "bounded_python_v3":
        fixed = len(HEADER) + len(FOOTER) + 1
        count = quota - fixed - 1
        if count < 1:
            raise ValueError("source quota cannot fit the complete-source channel")
        body = r"[\x09\x0a\x0d\x20-\x7e]"
        return {"regex":re.escape(HEADER)+body+"{1,"+str(count)+"}"+re.escape(FOOTER)+r"\n?",
                "max_body_lines":None,"max_line_bytes":None,"max_source_bytes":fixed+count,
                "ascii_only":True,"footer":FOOTER,"source_bytes_added":0}
    modern=config.get("generation_channel_control")=="bounded_python_v2"
    choices=list(LINES)
    line_bytes=MAX_LINE_BYTES
    if modern:
        short_name=r"[A-Za-z_][A-Za-z0-9_]{0,9}"
        choices[3]=short_name+r"(?:, ?"+short_name+r"){1,2}"+SPACE+OP+CHAR+r"{0,48}"
        line_bytes=127
    fixed = len(HEADER) + len(FOOTER) + 1
    lines = min(MAX_BODY_LINES, (quota - fixed - 1) // line_bytes)
    if lines < 1:
        raise ValueError("source quota cannot fit the bounded source channel")
    body = r"(?:\n| {0,40}(?:" + "|".join(choices) + r")\n)"
    pattern = re.escape(HEADER) + body + "{1," + str(lines) + "}" + re.escape(FOOTER) + r"\n?"
    maximum = fixed + lines * line_bytes
    assert maximum + 1 <= quota
    return {"regex":pattern, "max_body_lines":lines, "max_line_bytes":line_bytes,
            "max_source_bytes":maximum, "ascii_only":True,
            "footer":FOOTER, "source_bytes_added":0}

def validate(content, config):
    spec = specification(config)
    if not isinstance(content, str) or re.fullmatch(spec["regex"], content) is None:
        raise ValueError("reply violates "+config.get("generation_channel_control","bounded_python_v1")+" complete-source format")
    raw = content.encode("ascii")
    if len(raw) > spec["max_source_bytes"]:
        raise ValueError("bounded source exceeds its declared byte budget")
    return {"policy":config.get("generation_channel_control","bounded_python_v1"), "source_sha256":hashlib.sha256(raw).hexdigest(),
            "source_bytes":len(raw), "max_source_bytes":spec["max_source_bytes"], "source_bytes_added":0}
