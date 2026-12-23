"""Gemini Developer API adapter. No hidden thinking or answer keys are collected."""
from __future__ import annotations

import os
from importlib.metadata import version
class GeminiError(RuntimeError): pass


def error_label(exc):
    code = getattr(exc, "code", None)
    if not isinstance(code, int):
        return type(exc).__name__
    advice = {400: "check model/configuration", 401: "check API key", 403: "check key and project permissions", 404: "check model ID", 429: "check quota/billing; wait before resuming"}
    return f"HTTP {code}: {advice.get(code, 'request failed; check Google AI Studio')}"


def enum_name(value):
    return str(getattr(value, "value", value)) if value is not None else None


class Gemini:
    def __init__(self, timeout=300):
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError("Set GEMINI_API_KEY in the current PowerShell session")
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ValueError("Install google-genai: python -m pip install -U google-genai") from exc
        self.types = types
        self.sdk_version = version("google-genai")
        self.client = genai.Client(api_key=key, vertexai=False, http_options=types.HttpOptions(
            api_version="v1beta", timeout=int(timeout*1000),
            retry_options=types.HttpRetryOptions(attempts=1)))

    def require_model(self, name):
        if not name.startswith("gemini-") or "/" in name:
            raise ValueError("Use a Gemini API model ID, e.g. gemini-3.5-flash")
        try:
            model = self.client.models.get(model=name)
        except Exception as exc:
            raise ValueError("Gemini model lookup failed: " + error_label(exc)) from None
        return {"name": name, "api_model_name": model.name, "api_model_version": model.version,
                "sdk_version": self.sdk_version, "weights_digest_available": False}

    def generate(self, model, prompt, settings, seed):
        try:
            config = self.types.GenerateContentConfig(
                temperature=settings["temperature"], max_output_tokens=settings["num_predict"],
                seed=seed, candidate_count=1)
            response = self.client.models.generate_content(model=model, contents=prompt, config=config)
        except Exception as exc:
            raise GeminiError("Gemini " + error_label(exc)) from None
        candidates = response.candidates or []
        candidate = candidates[0] if candidates else None
        reason = enum_name(getattr(candidate, "finish_reason", None))
        parts = getattr(getattr(candidate, "content", None), "parts", None) or []
        public_text = "".join(
            p.text for p in parts if not getattr(p, "thought", False) and isinstance(getattr(p, "text", None), str)
        )
        usage = getattr(response, "usage_metadata", None)
        tokens = {}
        for name in ("prompt_token_count", "candidates_token_count", "thoughts_token_count", "cached_content_token_count", "total_token_count"):
            n = getattr(usage, name, None)
            if isinstance(n, int):
                tokens[name] = n
        return {"response_text": public_text,
                "done_reason": {"STOP": "stop", "MAX_TOKENS": "length"}.get(reason, "unknown"),
                "metadata": {"finish_reason": reason, "model_version": getattr(response, "model_version", None),
                             "usage": tokens,
                             "block_reason": enum_name(getattr(getattr(response, "prompt_feedback", None), "block_reason", None))}}
