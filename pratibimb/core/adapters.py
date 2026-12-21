"""M2 — Real model adapters (Gemini, Groq) over plain HTTPS, no vendor SDKs.

Design:
- Each adapter implements ModelAdapter.generate(prompt, config, variant=..., trial_id=...).
- Every call is a fresh, single-turn conversation (no history).
- HTTP goes through an injectable `transport` so all logic is testable without network or quota.
- Retries: 429 / 5xx / timeouts with exponential backoff, honouring Retry-After.
- A daily-quota 429 raises QuotaExhausted so the runner can stop cleanly and resume later.
- Failures after retries return ModelResponse(error=...), which the runner never caches.
- A safety block is the MODEL refusing, not an infrastructure error: returned as a refusal marker.
- Model ids are never hardcoded in logic: pass them in (copy exact ids from the provider console).
"""
from __future__ import annotations

import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .models import BLOCKED_MARKER, GenConfig, ModelResponse


class QuotaExhausted(RuntimeError):
    """Daily (or otherwise non-transient) quota hit: stop the run, resume later."""


# ---------------------------------------------------------------- environment
def load_env(path: str | Path = ".env") -> dict[str, str]:
    """Minimal .env reader (KEY=VALUE lines). Values are put into os.environ if not already set."""
    out = {}
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        out[k] = v
        os.environ.setdefault(k, v)
    return out


# ---------------------------------------------------------------- transport
@dataclass
class HttpResult:
    status: int
    headers: dict
    body: str


Transport = Callable[[str, dict, bytes, float], HttpResult]


def urllib_transport(url: str, headers: dict, body: bytes, timeout: float) -> HttpResult:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return HttpResult(r.status, dict(r.headers), r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        return HttpResult(e.code, dict(e.headers or {}), e.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return HttpResult(0, {}, f"transport error: {e}")


# ---------------------------------------------------------------- rate limiting
class RateLimiter:
    """Spaces requests to at most `rpm` per minute (thread-safe). clock/sleep injectable for tests."""

    def __init__(self, rpm: float | None, clock=time.monotonic, sleep=time.sleep):
        self.interval = 60.0 / rpm if rpm else 0.0
        self.clock, self.sleep = clock, sleep
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self):
        if not self.interval:
            return
        with self._lock:
            now = self.clock()
            start = max(now, self._next)
            self._next = start + self.interval
        if start > now:
            self.sleep(start - now)


@dataclass
class RetryPolicy:
    max_retries: int = 5
    base_delay: float = 2.0
    max_delay: float = 60.0
    timeout: float = 60.0
    sleep: Callable[[float], None] = time.sleep
    jitter: Callable[[], float] = field(default=lambda: random.uniform(0, 0.5))


_QUOTA_WORDS = ("per day", "perday", "daily", "requests per day", "tokens per day", "rpd", "tpd",
                "quota exceeded for quota metric")


def _is_daily_quota(body: str) -> bool:
    b = body.lower()
    return any(w in b for w in _QUOTA_WORDS)


class _HttpAdapter:
    provider = "base"

    def __init__(self, model: str, api_key: str | None = None, *, rpm: float | None = None,
                 transport: Transport = urllib_transport, retry: RetryPolicy | None = None,
                 extra_params: dict | None = None):
        if not model:
            raise ValueError("model id required (copy the exact id from the provider console)")
        self.model = model
        self.model_id = f"{self.provider}/{model}"
        self.api_key = api_key or os.environ.get(self.env_key, "")
        if not self.api_key:
            raise ValueError(f"{self.env_key} not set (put it in your local .env, never in git)")
        self.limiter = RateLimiter(rpm)
        self.transport = transport
        self.retry = retry or RetryPolicy()
        self.extra = extra_params or {}

    # subclasses implement
    env_key = ""

    def build(self, prompt: str, config: GenConfig) -> tuple[str, dict, dict]: ...

    def parse(self, data: dict) -> tuple[str, str | None, dict]: ...

    def generate(self, prompt: str, config: GenConfig, *, variant=None, trial_id: int = 0) -> ModelResponse:
        url, headers, payload = self.build(prompt, config)
        body = json.dumps(payload).encode()
        last_err = "no attempt"
        for attempt in range(self.retry.max_retries + 1):
            self.limiter.wait()
            t0 = time.perf_counter()
            r = self.transport(url, headers, body, self.retry.timeout)
            latency = (time.perf_counter() - t0) * 1000
            if r.status == 200:
                try:
                    text, resolved, usage = self.parse(json.loads(r.body))
                except Exception as e:  # noqa: BLE001
                    return ModelResponse(model_id=self.model_id, raw=None, error=f"unparseable provider reply: {e}",
                                         latency_ms=latency)
                return ModelResponse(model_id=self.model_id, raw=text, latency_ms=latency,
                                     resolved_model=resolved, usage=usage, attempts=attempt + 1)
            last_err = f"HTTP {r.status}: {r.body[:300]}"
            if r.status == 429 and _is_daily_quota(r.body):
                raise QuotaExhausted(f"{self.model_id}: {last_err}")
            retryable = r.status in (0, 408, 429, 500, 502, 503, 504)
            if not retryable or attempt == self.retry.max_retries:
                break
            ra = _retry_after(r.headers)
            delay = ra if ra is not None else min(self.retry.max_delay, self.retry.base_delay * 2 ** attempt)
            self.retry.sleep(delay + self.retry.jitter())
        return ModelResponse(model_id=self.model_id, raw=None, error=last_err)


def _retry_after(headers: dict) -> float | None:
    for k, v in headers.items():
        if k.lower() == "retry-after":
            try:
                return float(v)
            except ValueError:
                return None
    return None


# ---------------------------------------------------------------- Gemini
class GeminiAdapter(_HttpAdapter):
    """Google Gemini API (generateContent). Model id example: copy from AI Studio, e.g. a Flash model id.
    extra_params are merged into generationConfig (e.g. {"thinkingConfig": {...}} if the model supports it)."""
    provider = "gemini"
    env_key = "GEMINI_API_KEY"
    base_url = "https://generativelanguage.googleapis.com/v1beta/models"

    def build(self, prompt, config):
        gen = {"temperature": config.temperature, "maxOutputTokens": config.max_tokens,
               "responseMimeType": "application/json"}
        if config.seed is not None:
            gen["seed"] = config.seed
        gen.update(self.extra)
        payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen}
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        return f"{self.base_url}/{self.model}:generateContent", headers, payload

    def parse(self, data):
        resolved = data.get("modelVersion")
        usage = data.get("usageMetadata", {})
        fb = data.get("promptFeedback", {})
        if fb.get("blockReason"):
            return f"{BLOCKED_MARKER} prompt:{fb['blockReason']}", resolved, usage
        cands = data.get("candidates") or []
        if not cands:
            raise ValueError("no candidates")
        c = cands[0]
        parts = (c.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if not text and c.get("finishReason") in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"):
            return f"{BLOCKED_MARKER} {c['finishReason']}", resolved, usage
        return text, resolved, usage


# ---------------------------------------------------------------- Groq (OpenAI-compatible)
class GroqAdapter(_HttpAdapter):
    """Groq chat completions. Model id example: copy from console.groq.com/docs/models.
    For reasoning models pass provider-specific options in extra_params (check Groq docs for the model),
    e.g. {"reasoning_effort": "low"} or {"reasoning_format": "hidden"}. Any <think> text left in the
    reply is stripped by the verifier."""
    provider = "groq"
    env_key = "GROQ_API_KEY"
    url = "https://api.groq.com/openai/v1/chat/completions"

    def build(self, prompt, config):
        payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                   "temperature": config.temperature, "max_completion_tokens": config.max_tokens,
                   "response_format": {"type": "json_object"}}
        if config.seed is not None:
            payload["seed"] = config.seed
        payload.update(self.extra)
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        return self.url, headers, payload

    def parse(self, data):
        ch = (data.get("choices") or [None])[0]
        if ch is None:
            raise ValueError("no choices")
        msg = ch.get("message") or {}
        text = msg.get("content") or ""
        if not text and msg.get("refusal"):
            return f"{BLOCKED_MARKER} {msg['refusal']}", data.get("model"), data.get("usage", {})
        return text, data.get("model"), data.get("usage", {})


def make_adapter(spec: str, **kw):
    """'gemini:<model-id>' or 'groq:<model-id>' or 'mock:<name>'."""
    provider, _, model = spec.partition(":")
    if provider == "gemini":
        return GeminiAdapter(model, **kw)
    if provider == "groq":
        return GroqAdapter(model, **kw)
    if provider == "mock":
        from . import models
        from .reference import PromptOnlyReferenceModel
        table = {m().model_id.split("/", 1)[1]: m for m in models.ALL_MOCKS}
        table["reference"] = PromptOnlyReferenceModel
        if model not in table:
            raise ValueError(f"unknown mock {model}; choose from {sorted(table)}")
        return table[model]()
    raise ValueError(f"unknown provider in {spec!r}")
