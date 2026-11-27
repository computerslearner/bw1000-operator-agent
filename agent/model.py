"""OpenAI-compatible decision client; model output never executes as code."""
import json
import os
import time
import urllib.request


class ModelClient:
    def __init__(self, config):
        self.config = config.copy()

    def choose(self, candidates, history):
        feedback = [{key: row.get(key) for key in
                     ("candidate_id", "status", "score", "metric_us", "timing")}
                    for row in history]
        payload = {"model": self.config["name"], "messages": [
            {"role": "system", "content":
             "你是算子工程的候选选择器。仅从remaining中选择一个未测试的id。"
             "反馈是实际评测结果，失败或不稳定结果不能当作性能收益。"
             "只返回JSON对象：{\"candidate_id\":\"所选id\",\"reason\":\"简短理由\"}。"},
            {"role": "user", "content": json.dumps(
                {"backend": "hcu", "remaining": candidates, "feedback": feedback},
                ensure_ascii=False, allow_nan=False)}],
            "max_tokens": self.config["max_tokens"],
            "temperature": self.config["temperature"], "stream": False,
            "chat_template_kwargs": {"enable_thinking": self.config.get("enable_thinking", False)}}
        headers = {"Content-Type": "application/json"}
        key = os.environ.get("HLK_MODEL_API_KEY")
        if key:
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(
            self.config["base_url"].rstrip("/") + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode(), headers=headers)
        start = time.perf_counter()
        with urllib.request.urlopen(request, timeout=self.config["timeout_seconds"]) as response:
            raw = response.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            raise ValueError("model response exceeds size limit")
        data = json.loads(raw)
        if data.get("model") != self.config["name"]:
            raise ValueError("response model differs from the configured model")
        choice = json.loads(data["choices"][0]["message"]["content"])
        if (not isinstance(choice, dict) or not isinstance(choice.get("candidate_id"), str)
                or not isinstance(choice.get("reason", ""), str)):
            raise ValueError("model response must contain candidate_id and optional reason")
        usage = data.get("usage") or {}
        return choice["candidate_id"], {
            "model": data["model"], "reason": choice.get("reason", "")[:2000],
            "total_tokens": usage.get("total_tokens", 0),
            "usage_reported": "total_tokens" in usage,
            "wall_seconds": time.perf_counter() - start}
