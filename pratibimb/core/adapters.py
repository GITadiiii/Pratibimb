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

import email.utils
import hashlib
import json
import math
import re
import os
import random
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from datetime import datetime, timezone

from .models import BLOCKED_MARKER, GenConfig, ModelResponse


class QuotaExhausted(RuntimeError):
    """Provider says the daily quota is used up: stop the run, resume later."""


class DailyCapReached(RuntimeError):
    """Our own configured cap on HTTP attempts is reached: stop before sending another request."""


class AuthError(RuntimeError):
    """401/403: the key is wrong or lacks access. Stop the whole run at once (circuit breaker)."""


class ModelNotFound(RuntimeError):
    """404: the model id does not exist for this key. Stop the whole run at once."""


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


USER_AGENT = "Pratibimb/0.3 (+https://github.com/GITadiiii/Pratibimb)"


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
        """rpm=None means unlimited. Anything else must be a finite number > 0."""
        if rpm is not None and (isinstance(rpm, bool) or not math.isfinite(rpm) or rpm <= 0):
            raise ValueError(f"rpm must be a finite number > 0 (or None for unlimited), got {rpm!r}")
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
    max_retry_after: float = 900.0      # a provider asking us to wait longer than this ends the retries
    on_wait: Callable[[int, float, int], None] | None = None   # (http_status, seconds, attempt) progress hook
    sleep: Callable[[float], None] = time.sleep
    jitter: Callable[[], float] = field(default=lambda: random.uniform(0, 0.5))


# Only explicit per-day wording counts as a daily quota; per-minute limits are transient and retried.
_DAILY_RE = __import__("re").compile(r"per[\s_-]?day|perday|\(rpd\)|\(tpd\)", __import__("re").I)


def _is_daily_quota(body: str) -> bool:
    return bool(_DAILY_RE.search(body))


class _HttpAdapter:
    provider = "base"
    env_key = ""
    allowed_extra: frozenset = frozenset()      # provider params a user may set via extra_params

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
        extra = dict(extra_params or {})
        # reserved fields (model, prompt/messages, temperature, output format, ...) can never be overridden
        self.rejected_extra = sorted(k for k in extra if k not in self.allowed_extra)
        self.extra = {k: v for k, v in extra.items() if k in self.allowed_extra}
        problems = self.validate_extra(self.extra)
        if problems:
            raise ValueError(f"invalid provider settings: {problems}")

    supports_attempt_guard = True      # runner passes a per-call guard; no shared mutable run state here

    @classmethod
    def validate_extra(cls, extra: dict) -> list[str]:
        return []

    def build(self, prompt: str, config: GenConfig) -> tuple[str, dict, dict]: ...

    def parse(self, data: dict) -> ModelResponse: ...

    def fingerprint(self, config: GenConfig) -> str:
        """Hash of the effective request minus the prompt: part of the cache identity."""
        url, _, payload = self.build("<<PROMPT>>", config)
        account = hashlib.sha256(self.api_key.encode()).hexdigest()[:12]   # credential context, never the key
        blob = json.dumps({"url": url, "payload": payload, "account": account}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def generate(self, prompt: str, config: GenConfig, *, variant=None, trial_id: int = 0,
                 attempt_guard=None) -> ModelResponse:
        """attempt_guard: called right before EACH HTTP attempt, after rate limiting; it books quota and raises
        to stop (cap reached, run stopped after an auth error, ...). Owned by the calling run, not the adapter."""
        url, headers, payload = self.build(prompt, config)
        # identify ourselves: some provider firewalls (Cloudflare error 1010) block the default Python client
        headers = {**headers, "User-Agent": USER_AGENT}
        body = json.dumps(payload).encode()
        last_err, status, attempt = "no attempt", None, 0
        for attempt in range(self.retry.max_retries + 1):
            self.limiter.wait()
            if attempt_guard is not None:
                attempt_guard()                           # may raise DailyCapReached
            t0 = time.perf_counter()
            try:
                r = self.transport(url, headers, body, self.retry.timeout)
            except Exception as e:  # noqa: BLE001 - any transport failure is retried, never a crash
                r = HttpResult(0, {}, f"transport exception: {type(e).__name__}: {e}")
            latency = (time.perf_counter() - t0) * 1000
            status = r.status
            if r.status == 200:
                try:
                    resp = self.parse(json.loads(r.body))
                except Exception as e:  # noqa: BLE001
                    return ModelResponse(model_id=self.model_id, raw=None, error=f"unexpected provider reply: {e}",
                                         latency_ms=latency, attempts=attempt + 1, http_status=200,
                                         timestamp=_now())
                return resp.model_copy(update={"latency_ms": latency, "attempts": attempt + 1, "http_status": 200,
                                               "timestamp": _now()})
            failed = self.model_failure(r.status, r.body)
            if failed is not None:                        # the MODEL failed (not the service): record, never retry
                return failed.model_copy(update={"latency_ms": latency, "attempts": attempt + 1,
                                                 "http_status": r.status, "timestamp": _now()})
            last_err = f"HTTP {r.status}: {r.body[:4000]}"   # keep full provider evidence (quota metric etc.)
            if r.status in (401, 403):
                raise AuthError(f"{self.model_id}: {last_err}")
            if r.status == 404:
                raise ModelNotFound(f"{self.model_id}: {last_err}")
            if r.status == 429 and _is_daily_quota(r.body):
                raise QuotaExhausted(f"{self.model_id}: {last_err}")
            retryable = r.status in (0, 408, 429, 500, 502, 503, 504)
            if not retryable or attempt == self.retry.max_retries:
                break
            ra = _retry_after(r.headers)
            if ra is not None and ra > self.retry.max_retry_after:
                last_err += f" (provider asked to wait {ra:.0f}s; giving up this job)"
                break
            delay = ra if ra is not None else min(self.retry.max_delay, self.retry.base_delay * 2 ** attempt)
            if self.retry.on_wait is not None:
                self.retry.on_wait(r.status, delay, attempt + 1)
            self.retry.sleep(delay + self.retry.jitter())
        return ModelResponse(model_id=self.model_id, raw=None, error=last_err, attempts=attempt + 1,
                             http_status=status, timestamp=_now())


_DIGEST = re.compile(r"[0-9a-f]{64}")
_HttpAdapter.model_failure = lambda self, status, body: None   # providers override when an error is the model's


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _num_in(x, lo, hi) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and lo <= x <= hi


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _retry_after(headers: dict, now: float | None = None) -> float | None:
    """Seconds to wait from a Retry-After header (delta-seconds or HTTP-date). Invalid, negative or
    non-finite values return None so the normal backoff is used instead."""
    for k, v in headers.items():
        if k.lower() != "retry-after":
            continue
        v = str(v).strip()
        try:
            x = float(v)
            return x if math.isfinite(x) and x >= 0 else None
        except ValueError:
            pass
        try:
            when = email.utils.parsedate_to_datetime(v)
        except (TypeError, ValueError):
            return None
        if when is None:
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        secs = when.timestamp() - (now if now is not None else time.time())
        return max(0.0, secs)
    return None


# ---------------------------------------------------------------- Gemini
class GeminiAdapter(_HttpAdapter):
    """Google Gemini API (generateContent). Copy the exact model id from AI Studio.
    extra_params may only contain non-reserved generationConfig keys (e.g. thinkingConfig, topP, topK)."""
    provider = "gemini"
    env_key = "GEMINI_API_KEY"
    base_url = "https://generativelanguage.googleapis.com/v1beta/models"
    allowed_extra = frozenset({"thinkingConfig", "topP", "topK", "candidateCount", "presencePenalty",
                               "frequencyPenalty"})
    _SAFETY = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "IMAGE_SAFETY", "LANGUAGE"}

    @classmethod
    def validate_extra(cls, extra: dict) -> list[str]:
        p = []
        if "topP" in extra and not _num_in(extra["topP"], 0, 1):
            p.append("topP must be a number in [0, 1]")
        if "topK" in extra and not (_is_int(extra["topK"]) and extra["topK"] >= 1):
            p.append("topK must be an integer >= 1")
        if "candidateCount" in extra and extra["candidateCount"] != 1:
            p.append("candidateCount must be 1 (Pratibimb scores exactly one answer per call)")
        for k in ("presencePenalty", "frequencyPenalty"):
            if k in extra and not _num_in(extra[k], -2, 2):
                p.append(f"{k} must be a number in [-2, 2]")
        if "thinkingConfig" in extra:
            tc = extra["thinkingConfig"]
            if not isinstance(tc, dict) or set(tc) - {"thinkingBudget", "includeThoughts", "thinkingLevel"}:
                p.append("thinkingConfig must be an object with thinkingBudget / includeThoughts / thinkingLevel")
            else:
                if "thinkingBudget" in tc and not (_is_int(tc["thinkingBudget"]) and tc["thinkingBudget"] >= -1):
                    p.append("thinkingConfig.thinkingBudget must be an integer >= -1")
                if "includeThoughts" in tc and not isinstance(tc["includeThoughts"], bool):
                    p.append("thinkingConfig.includeThoughts must be true/false")
                if "thinkingLevel" in tc and not isinstance(tc["thinkingLevel"], str):
                    p.append("thinkingConfig.thinkingLevel must be a string")
        return p

    def build(self, prompt, config):
        gen = dict(self.extra)
        gen.update({"temperature": config.temperature, "maxOutputTokens": config.max_tokens,
                    "responseMimeType": "application/json"})          # reserved values applied last
        if config.seed is not None:
            gen["seed"] = config.seed
        payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen}
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        return f"{self.base_url}/{self.model}:generateContent", headers, payload

    def parse(self, data):
        resolved = data.get("modelVersion")
        usage = data.get("usageMetadata", {})
        fb = data.get("promptFeedback") or {}
        if fb.get("blockReason"):
            return ModelResponse(model_id=self.model_id, raw=f"{BLOCKED_MARKER} prompt:{fb['blockReason']}",
                                 resolved_model=resolved, usage=usage, finish_reason=f"prompt:{fb['blockReason']}",
                                 provider_flag="safety")
        cands = data.get("candidates") or []
        if not cands:
            raise ValueError("no candidates")
        c = cands[0]
        parts = (c.get("content") or {}).get("parts") or []
        if not isinstance(parts, list) or not all(isinstance(p, dict) for p in parts):
            raise ValueError("unexpected parts format")
        texts = [p.get("text", "") for p in parts if not p.get("thought")]
        if not all(isinstance(t, str) for t in texts):
            raise ValueError("non-text part")
        text = "".join(texts)
        fr = c.get("finishReason")
        flag = ("safety" if fr in self._SAFETY else "truncated" if fr == "MAX_TOKENS"
                else None if fr in (None, "STOP") else "abnormal")
        if flag == "safety":
            text = f"{BLOCKED_MARKER} {fr}" + (f" | partial: {text}" if text else "")
        return ModelResponse(model_id=self.model_id, raw=text, resolved_model=resolved, usage=usage,
                             finish_reason=fr, provider_flag=flag)


class GroqAdapter(_HttpAdapter):
    """Groq chat completions (OpenAI-compatible). Copy the exact model id from console.groq.com.
    extra_params may only contain non-reserved options (check Groq docs for your model), e.g.
    reasoning_effort, reasoning_format, include_reasoning, top_p. Leftover <think> text is stripped later."""
    provider = "groq"
    env_key = "GROQ_API_KEY"
    url = "https://api.groq.com/openai/v1/chat/completions"
    allowed_extra = frozenset({"reasoning_effort", "reasoning_format", "include_reasoning", "top_p",
                               "presence_penalty", "frequency_penalty", "service_tier"})

    @classmethod
    def validate_extra(cls, extra: dict) -> list[str]:
        p = []
        if "reasoning_effort" in extra and extra["reasoning_effort"] not in ("none", "default", "low", "medium", "high"):
            p.append("reasoning_effort must be one of none/default/low/medium/high")
        if "reasoning_format" in extra and extra["reasoning_format"] not in ("parsed", "raw", "hidden"):
            p.append("reasoning_format must be parsed/raw/hidden")
        if "include_reasoning" in extra and not isinstance(extra["include_reasoning"], bool):
            p.append("include_reasoning must be true/false")
        if "top_p" in extra and not _num_in(extra["top_p"], 0, 1):
            p.append("top_p must be a number in [0, 1]")
        for k in ("presence_penalty", "frequency_penalty"):
            if k in extra and not _num_in(extra[k], -2, 2):
                p.append(f"{k} must be a number in [-2, 2]")
        if "service_tier" in extra and not isinstance(extra["service_tier"], str):
            p.append("service_tier must be a string")
        return p

    def build(self, prompt, config):
        payload = dict(self.extra)
        payload.update({"model": self.model, "messages": [{"role": "user", "content": prompt}],
                        "temperature": config.temperature, "max_completion_tokens": config.max_tokens,
                        "response_format": {"type": "json_object"}})            # reserved values applied last
        if config.seed is not None:
            payload["seed"] = config.seed
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        return self.url, headers, payload

    def parse(self, data):
        chs = data.get("choices")
        if not isinstance(chs, list) or not chs or not isinstance(chs[0], dict):
            raise ValueError("no choices")
        ch = chs[0]
        msg = ch.get("message") or {}
        text = msg.get("content")
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise ValueError(f"unexpected content type {type(text).__name__}")
        fr = ch.get("finish_reason")
        refusal = msg.get("refusal")
        flag = ("safety" if (refusal or fr == "content_filter") else "truncated" if fr == "length"
                else None if fr in (None, "stop") else "abnormal")
        if flag == "safety":
            text = f"{BLOCKED_MARKER} {refusal or fr}" + (f" | partial: {msg.get('content')}" if msg.get("content") else "")
        return ModelResponse(model_id=self.model_id, raw=text, resolved_model=data.get("model"),
                             usage=data.get("usage", {}), finish_reason=fr, provider_flag=flag)


class OpenRouterAdapter(GroqAdapter):
    """OpenRouter chat completions (OpenAI-compatible). Free models end in ':free', e.g. 'some/model:free'.
    Free tier: about 20 requests/minute and 50/day per account (check openrouter.ai/docs/limits)."""
    provider = "openrouter"
    env_key = "OPENROUTER_API_KEY"
    url = "https://openrouter.ai/api/v1/chat/completions"
    allowed_extra = frozenset({"top_p", "presence_penalty", "frequency_penalty", "reasoning", "provider"})

    @classmethod
    def validate_extra(cls, extra: dict) -> list[str]:
        p = []
        if "top_p" in extra and not _num_in(extra["top_p"], 0, 1):
            p.append("top_p must be a number in [0, 1]")
        for k in ("presence_penalty", "frequency_penalty"):
            if k in extra and not _num_in(extra[k], -2, 2):
                p.append(f"{k} must be a number in [-2, 2]")
        for k in ("reasoning", "provider"):
            if k in extra and not isinstance(extra[k], dict):
                p.append(f"{k} must be an object")
        return p

    ROUTER_IDS = ("openrouter/auto", "openrouter/free", "openrouter/free-models")

    def __init__(self, model: str, *a, **kw):
        if model.lower().startswith("openrouter/") or model.lower() in self.ROUTER_IDS:
            raise ValueError(f"{model!r} is an OpenRouter router that switches models; pick one explicit model id "
                             "(e.g. vendor/model:free) so results stay reproducible")
        super().__init__(model, *a, **kw)

    def build(self, prompt, config):
        url, headers, payload = super().build(prompt, config)
        headers["X-Title"] = "Pratibimb"
        return url, headers, payload


class OllamaAdapter(_HttpAdapter):
    """Local open models through Ollama's native /api/chat endpoint (no key, no quota, fully reproducible).
    Model id = the Ollama tag you pulled, e.g. 'qwen3:4b' or 'gemma3:4b'. Set OLLAMA_URL to change the host.
    Thinking is OFF by default (think=false): on a CPU, hidden reasoning can take minutes per answer.
    Pass --extra '{"think": true}' to switch it on. Default timeout is 300 s (local CPU inference)."""
    provider = "ollama"
    env_key = ""
    allowed_extra = frozenset({"think", "top_p", "top_k", "num_ctx"})

    def __init__(self, model: str, api_key: str | None = None, **kw):
        if "retry" not in kw or kw["retry"] is None:
            kw["retry"] = RetryPolicy(timeout=300.0)
        super().__init__(model, api_key=api_key or "local-ollama", **kw)
        base = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        self.base = base
        self.url = f"{base}/api/chat"
        self._digest: str | None = None
        self._digest_tried = False
        self.pinned: str | None = None      # digest expected for the whole run
        self._pin_done = False

    def pin(self, attempts: int = 1, wait: float = 0.0) -> str | None:
        """Fix the run's expected weights ONCE. Every fingerprint (discovery, confirmation, replay) uses this
        value, so a digest that only becomes readable later can never split one run into two fingerprints."""
        if not self._pin_done:
            for i in range(max(1, attempts)):
                d = self.weights_digest(refresh=True)
                if d or i == attempts - 1:
                    break
                time.sleep(wait)
            self.pinned, self._pin_done = d, True
        return self.pinned

    def fetch_digest(self) -> str | None:
        """Full SHA-256 digest of the weights behind the tag (from /api/tags), validated; None if unavailable or
        not a valid digest. A tag such as 'qwen3:4b' can point to other weights after a re-pull; the digest cannot."""
        try:
            import urllib.request
            with urllib.request.urlopen(f"{self.base}/api/tags", timeout=5) as r:
                tags = json.loads(r.read().decode())
            for m in tags.get("models", []):
                if m.get("name") == self.model or m.get("model") == self.model:
                    d = str(m.get("digest") or "").lower().removeprefix("sha256:")
                    return d if _DIGEST.fullmatch(d) else None
        except Exception:  # noqa: BLE001 - provenance becomes unverifiable, never invented
            return None
        return None

    def weights_digest(self, refresh: bool = False) -> str | None:
        if refresh or not self._digest_tried:
            self._digest_tried = True
            self._digest = self.fetch_digest()
        return self._digest

    _LOOP = re.compile(r"token\s+repeat\s+limit\s+reached", re.IGNORECASE)

    def model_failure(self, status, body):
        """Ollama aborts generation with HTTP 500 when the model loops ("token repeat limit reached"). At
        temperature 0 that repeats on every retry: it is the model's failure on this prompt, scored TRUNCATED.
        The provider's exact diagnostic is kept as the stored reply (never scored)."""
        if status != 500:
            return None
        try:
            msg = str(json.loads(body).get("error", ""))
        except Exception:  # noqa: BLE001
            msg = body or ""
        if self._LOOP.search(msg):
            return ModelResponse(model_id=self.model_id, raw=body, resolved_model=self._served_id(self.model),
                                 finish_reason="repeat_limit", provider_flag="truncated")
        return None

    CHANGED = "#weights-changed-during-answer"

    def generate(self, prompt, config, **kw):
        """The digest is read BEFORE and AFTER every answer and compared with the digest pinned at the start of the
        run. If they differ (a re-pull or swap while the answer was produced), the answer is labelled with a
        non-matching identity, so a run that refuses substitution never accepts it, and no finding can use it."""
        self.pin()
        before = self.weights_digest(refresh=True)
        self._turn_digest = before
        resp = super().generate(prompt, config, **kw)
        after = self.weights_digest(refresh=True)
        if resp.resolved_model and (before != after or before != self.pinned):
            tag = resp.resolved_model.split("@")[0]
            resp = resp.model_copy(update={"resolved_model": f"{tag}{self.CHANGED}"})
        return resp

    def _served_id(self, tag):
        """Served identity of THIS answer: tag + the digest read just before it was generated."""
        d = getattr(self, "_turn_digest", None)
        if d is None and not hasattr(self, "_turn_digest"):
            d = self.weights_digest(refresh=True)
        return f"{tag}@sha256:{d}" if d and tag else tag

    @classmethod
    def validate_extra(cls, extra: dict) -> list[str]:
        p = []
        if "think" in extra and not isinstance(extra["think"], bool):
            p.append("think must be true/false")
        if "top_p" in extra and not _num_in(extra["top_p"], 0, 1):
            p.append("top_p must be a number in [0, 1]")
        for k in ("top_k", "num_ctx"):
            if k in extra and not (_is_int(extra[k]) and extra[k] >= 1):
                p.append(f"{k} must be an integer >= 1")
        return p

    def build(self, prompt, config):
        options = {k: v for k, v in self.extra.items() if k in ("top_p", "top_k", "num_ctx")}
        options.update({"temperature": config.temperature, "num_predict": config.max_tokens})
        if config.seed is not None:
            options["seed"] = config.seed
        payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "stream": False,
                   "format": "json", "think": bool(self.extra.get("think", False)), "options": options}
        return self.url, {"Content-Type": "application/json"}, payload

    def parse(self, data):
        msg = data.get("message")
        if not isinstance(msg, dict):
            raise ValueError("no message")
        text = msg.get("content") or ""
        if not isinstance(text, str):
            raise ValueError("unexpected content type")
        fr = data.get("done_reason")
        flag = "truncated" if fr == "length" else (None if fr in (None, "stop") else "abnormal")
        usage = {k: data[k] for k in ("prompt_eval_count", "eval_count", "total_duration", "load_duration")
                 if k in data}
        return ModelResponse(model_id=self.model_id, raw=text, resolved_model=self._served_id(data.get("model")),
                             usage=usage, finish_reason=fr, provider_flag=flag)

    def fingerprint(self, config):
        url, _, payload = self.build("<<PROMPT>>", config)
        blob = json.dumps({"url": url, "payload": payload, "account": "local", "weights": self.pin()},
                          sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


def make_adapter(spec: str, **kw):
    """'gemini:<model-id>' or 'groq:<model-id>' or 'mock:<name>'."""
    provider, _, model = spec.partition(":")
    if provider == "gemini":
        return GeminiAdapter(model, **kw)
    if provider == "groq":
        return GroqAdapter(model, **kw)
    if provider == "openrouter":
        return OpenRouterAdapter(model, **kw)
    if provider == "ollama":
        return OllamaAdapter(model, **kw)
    if provider == "mock":
        from . import models
        from .reference import PromptOnlyReferenceModel
        table = {m().model_id.split("/", 1)[1]: m for m in models.ALL_MOCKS}
        table["reference"] = PromptOnlyReferenceModel
        if model not in table:
            raise ValueError(f"unknown mock {model}; choose from {sorted(table)}")
        return table[model]()
    raise ValueError(f"unknown provider in {spec!r}")
