"""Adapter for a llama.cpp server (llama-server) with an open-weight GGUF model.

It has the same three methods as the Gemini adapter: require_model, generate and
the shared error type.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.request
from gemini_adapter import GeminiError

# An explicit system message stops chat templates from adding their own long default.
SYSTEM = "You are a helpful assistant."


class Local:
    def __init__(self, url, model_file, timeout=300):
        self.url, self.file, self.timeout = url.rstrip("/"), Path(model_file), timeout
        # At temperature 0 an identical prompt and seed gives the same answer again.
        self.seen = {}
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _call(self, path, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.url + path, data, {"Content-Type": "application/json"})
        try:
            with self.opener.open(request, timeout=self.timeout) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            raise GeminiError("Local server: " + type(exc).__name__) from None

    def require_model(self, name):
        props = self._call("/props")
        if Path(props["model_path"]).resolve() != self.file.resolve():
            raise ValueError("The server is running a different model file")
        digest = hashlib.sha256()
        with self.file.open("rb") as f:
            while chunk := f.read(1 << 24):
                digest.update(chunk)
        return {"name": name, "gguf_sha256": digest.hexdigest(),
                "server_build": props.get("build_info"), "system_message": SYSTEM, "thinking": False,
                "identical_prompts": "answered once per session, then reused and marked"}

    def generate(self, model, prompt, settings, seed):
        if (prompt, seed) in self.seen:
            old = self.seen[prompt, seed]
            return {**old, "metadata": {**old["metadata"], "reused": True}}
        r = self._call("/v1/chat/completions", {
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "temperature": settings["temperature"], "seed": seed, "max_tokens": settings["num_predict"],
            "chat_template_kwargs": {"enable_thinking": False}})
        choice, usage = r["choices"][0], r.get("usage", {})
        reason = choice["finish_reason"]
        result = {"response_text": choice["message"].get("content") or "",
                "done_reason": reason if reason in ("stop", "length") else "unknown",
                "metadata": {"model_version": model,
                             "usage": {"prompt_token_count": usage.get("prompt_tokens"),
                                       "candidates_token_count": usage.get("completion_tokens")}}}
        self.seen[prompt, seed] = result
        return result
