"""Adapter for a model served by Ollama on this computer. No API key, no cost.

It has the same two methods as the Gemini adapter, require_model and generate,
and the shared error type. Hidden thinking text is discarded, not saved.
"""
from __future__ import annotations
import json
import urllib.error
import urllib.request
from gemini_adapter import GeminiError

# Room for the prompt (well under 2,000 tokens) on top of the output cap.
# Ollama silently cuts prompts that do not fit into num_ctx.
PROMPT_ROOM = 4096
# Model files can ship their own penalties, which change answers even at
# temperature 0. Switch them off so that every model runs under the same rule.
NO_PENALTIES = {"repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}


class Ollama:
    source = "local_ollama_public_response"

    def __init__(self, budget, think=False, timeout=3600, port=11434):
        self.base, self.timeout = f"http://127.0.0.1:{port}", timeout
        # These replace the Gemini-only entries in the run settings.
        self.settings = {"think": think, "num_ctx": PROMPT_ROOM + budget, **NO_PENALTIES,
                         "api_version": "ollama /api/generate"}
        self.digest = None
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _open(self, path, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.base + path, data, {"Content-Type": "application/json"})
        try:
            return self.opener.open(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            raise GeminiError(f"Ollama HTTP {exc.code}: " + exc.read(500).decode("utf-8", "replace")) from None
        except OSError as exc:
            raise GeminiError(f"Cannot reach Ollama at {self.base} ({type(exc).__name__}). Is Ollama running?") from None

    def _json(self, path, body=None):
        try:
            with self._open(path, body) as r:
                return json.loads(r.read())
        except (OSError, ValueError) as exc:
            raise GeminiError("Ollama: " + type(exc).__name__) from None

    def _find(self, name):
        return next((m for m in self._json("/api/tags").get("models") or [] if name in (m.get("name"), m.get("model"))), None)

    def pull(self, name):
        """Download the model unless it is already installed."""
        if self._find(name):
            return
        print(f"Downloading {name} (once only)", flush=True)
        shown = None
        try:
            with self._open("/api/pull", {"model": name}) as r:
                for line in r:
                    s = json.loads(line)
                    if s.get("error"):
                        raise GeminiError("Ollama: " + s["error"])
                    total = s.get("total")
                    text = f"{100*s.get('completed', 0)//total}%" if total else s.get("status")
                    if text != shown:
                        print("\r" + str(text).ljust(40), end="", flush=True)
                        shown = text
        except (OSError, ValueError) as exc:
            raise GeminiError("Ollama download: " + type(exc).__name__) from None
        print(flush=True)

    def require_model(self, name):
        m = self._find(name)
        if m is None:
            raise ValueError(f"{name} is not installed. Run: ollama pull {name}")
        if m.get("remote_host") or m.get("remote_model") or not m.get("size"):
            raise ValueError(f"{name} is a cloud model. Use one that runs on this computer.")
        self.digest = m["digest"]
        details = m.get("details") or {}
        return {"name": name, "digest": m["digest"], "size": m["size"],
                "parameter_size": details.get("parameter_size"), "quantization": details.get("quantization_level")}

    def generate(self, model, prompt, settings, seed):
        r = self._json("/api/generate", {
            "model": model, "prompt": prompt, "stream": False, "think": settings["think"], "keep_alive": "30m",
            "options": {"temperature": settings["temperature"], "seed": seed,
                        "num_predict": settings["num_predict"], "num_ctx": settings["num_ctx"],
                        **{k: settings[k] for k in NO_PENALTIES}}})
        if r.get("error") or r.get("done") is not True or not isinstance(r.get("response"), str):
            raise GeminiError("Ollama: " + str(r.get("error") or "incomplete response"))
        reason = r.get("done_reason")
        usage = {"prompt_token_count": r.get("prompt_eval_count"), "candidates_token_count": r.get("eval_count")}
        return {"response_text": r["response"],
                "done_reason": reason if reason in ("stop", "length") else "unknown",
                "metadata": {"finish_reason": reason, "model_version": self.digest,
                             "usage": {k: v for k, v in usage.items() if isinstance(v, int)}}}
