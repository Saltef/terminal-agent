"""Minimal client for any OpenAI-compatible /chat/completions endpoint
(Ollama, vLLM, llama.cpp server, Cohere's compatibility API, other hosted APIs)."""
from __future__ import annotations

import os
import threading
import time

import requests


class ChatClient:
    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 512, timeout: int = 180):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.temperature, self.max_tokens, self.timeout = model, temperature, max_tokens, timeout
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}
        self._local = threading.local()  # one client is shared by worker threads

    @property
    def last_finish_reason(self):
        """finish_reason of this thread's last reply ("length" = cut off at max_tokens)."""
        return getattr(self._local, "finish_reason", None)

    @classmethod
    def from_env(cls, prefix: str, **kw):
        """Reads {prefix}_BASE_URL, {prefix}_MODEL, {prefix}_API_KEY (e.g. STUDENT_*, TEACHER_*)."""
        base, model = os.environ.get(f"{prefix}_BASE_URL"), os.environ.get(f"{prefix}_MODEL")
        if not base or not model:
            raise SystemExit(f"Set {prefix}_BASE_URL and {prefix}_MODEL (see .env.example)")
        if os.environ.get(f"{prefix}_MAX_TOKENS"):  # reasoning models need room before the JSON action
            kw["max_tokens"] = int(os.environ[f"{prefix}_MAX_TOKENS"])
        return cls(base, model, os.environ.get(f"{prefix}_API_KEY"), **kw)

    def chat(self, messages: list[dict], temperature: float | None = None) -> str:
        body = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens,
                "temperature": self.temperature if temperature is None else temperature}
        for attempt in range(4):
            try:
                r = requests.post(self.url, json=body, headers=self.headers, timeout=self.timeout)
                if r.status_code == 200:
                    j = r.json()
                    for k in self.usage:
                        self.usage[k] += (j.get("usage") or {}).get(k, 0) or 0
                    self._local.finish_reason = j["choices"][0].get("finish_reason")
                    return j["choices"][0]["message"]["content"] or ""
                if r.status_code not in (408, 429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            except requests.RequestException as e:
                if attempt == 3:
                    raise RuntimeError(str(e))
            time.sleep(2 ** attempt)
        raise RuntimeError("request failed after retries")
