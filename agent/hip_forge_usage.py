"""Keep actual cost and the body-only experimental allowance separate."""


MODES = ("on","off","selective")
COMPLETION_CAP = 16384
REASONING_CAP = 8192


def generation_reserve(seconds, elapsed, first):
    """Estimate only the reasoning channel. The completion cap stays at 16K.

    The slow first draft measured 8732 completions in 554s. Use 14 tokens/s,
    reserve 120s for delivery, 30s per check and 1024 content tokens per call.
    A first draft gets 60% of the two-call time. Unused time goes to repair.
    """
    free = seconds - elapsed - 120
    usable = (free - 60) * .6 if first else free - 30
    reason = min(REASONING_CAP, int((usable * 14 - 1024) // 128) * 128)
    return dict(seconds=seconds,elapsed=elapsed,first=first,reasoning_cap=max(0,reason))


def panel_limit(policy, arm):
    if policy is None:
        return 4096
    # Retain the exact off-only developer comparison protocol.
    return 12288 if arm == "M2" and policy == "off" else COMPLETION_CAP


def request_thinking(policy, role, schema, payload=None):
    """Classify a request from its executable permission, including the single-agent arm."""
    if policy != "selective":
        return policy
    action = schema.get("properties",{}).get("action",{}).get("enum",[])
    rewrite = role in ("coder","debugger","single_agent") and action in (["slot_patch"],["custom_hip_patch"])
    stage = ((payload or {}).get("current_failure") or {}).get("stage","")
    repair = role in ("debugger","single_agent") and stage.startswith(("gate1_", "gate2_"))
    return "on" if role in ("gen_coder","gen_debugger") or rewrite or repair else "off"


def split_usage(usage):
    completion = usage.get("completion_tokens")
    details = usage.get("completion_tokens_details") or {}
    reason = details.get("reasoning_tokens", usage.get("reasoning_tokens"))
    if type(completion) is not int or type(reason) is not int or not 0 <= reason <= completion:
        return dict(reasoning_tokens=None, content_tokens=None)
    return dict(reasoning_tokens=reason, content_tokens=completion-reason)


class TokenAccount:
    def init_tokens(self, thinking):
        self.thinking = thinking
        self.tokens = self.charged_tokens = self.prompt_tokens = 0
        self.content_tokens = self.reasoning_tokens = 0
        self.unknown = False

    def charge(self, row):
        p, c = row.get("prompt_tokens"), row.get("completion_tokens")
        if type(p) is not int or type(c) is not int or min(p, c) <= 0:
            self.unknown = True
            return
        self.tokens += p+c
        self.prompt_tokens += p
        if self.thinking is None:
            self.charged_tokens += p+c
            return
        split = split_usage(row)
        self.charged_tokens += c if split["content_tokens"] is None else split["content_tokens"]
        for field, value in split.items():
            prev = getattr(self, field)
            setattr(self, field, prev+value if prev is not None and value is not None else None)

    def token_snapshot(self):
        if self.thinking is None:
            return {}
        return dict(thinking=self.thinking, prompt_tokens=self.prompt_tokens, content_tokens=self.content_tokens,
                    reasoning_tokens=self.reasoning_tokens, charged_tokens=self.charged_tokens)
