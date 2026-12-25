"""M2 checkpoint: adapters and runner against a SIMULATED API (no network, no quota)."""
import json

import pytest

from pratibimb.core.adapters import (GeminiAdapter, GroqAdapter, HttpResult, QuotaExhausted, RateLimiter,
                                     RetryPolicy, load_env, make_adapter)
from pratibimb.core.models import GenConfig
from pratibimb.core.operators import build_experiment_a
from pratibimb.core.reference import PromptOnlyReferenceModel
from pratibimb.core.runner import ResponseCache, run_with_report
from pratibimb.core.scenarios import Track, generate_arith, generate_lending
from pratibimb.core.verifier import Status

REF = PromptOnlyReferenceModel()


class FakeAPI:
    """Answers like a real provider, computing answers from the prompt with the reference model.
    `script` is a list of status codes to return before succeeding (per call, consumed in order)."""

    def __init__(self, provider, script=(), daily_quota_after=None, retry_after=None, body_override=None):
        self.provider, self.script = provider, list(script)
        self.calls, self.daily_quota_after, self.retry_after = 0, daily_quota_after, retry_after
        self.body_override = body_override
        self.seen = []

    def __call__(self, url, headers, body, timeout):
        self.calls += 1
        payload = json.loads(body)
        self.seen.append((url, headers, payload))
        if self.daily_quota_after is not None and self.calls > self.daily_quota_after:
            return HttpResult(429, {}, '{"error": {"message": "Rate limit reached: requests per day (RPD)"}}')
        if self.script:
            code = self.script.pop(0)
            h = {"Retry-After": str(self.retry_after)} if self.retry_after is not None else {}
            return HttpResult(code, h, '{"error": "busy"}')
        if self.body_override is not None:
            return HttpResult(200, {}, json.dumps(self.body_override))
        if self.provider == "gemini":
            prompt = payload["contents"][0]["parts"][0]["text"]
            text = json.dumps(REF.answer(prompt))
            return HttpResult(200, {}, json.dumps({"candidates": [{"content": {"parts": [{"text": text}]},
                                                                   "finishReason": "STOP"}],
                                                   "modelVersion": "fake-gemini-001", "usageMetadata": {"x": 1}}))
        prompt = payload["messages"][0]["content"]
        text = "<think>working</think>" + json.dumps(REF.answer(prompt))
        return HttpResult(200, {}, json.dumps({"choices": [{"message": {"content": text}}], "model": "fake-groq-1"}))


NOSLEEP = RetryPolicy(sleep=lambda s: None, jitter=lambda: 0.0)


def gem(api, **kw):
    return GeminiAdapter("fake-model", api_key="k", transport=api, retry=kw.pop("retry", NOSLEEP), **kw)


def groq(api, **kw):
    return GroqAdapter("fake-model", api_key="k", transport=api, retry=kw.pop("retry", NOSLEEP), **kw)


@pytest.fixture(scope="module")
def exp():
    return build_experiment_a(generate_lending(4, Track.A_RULES, seed=1) + generate_arith(4, seed=2))


def test_gemini_request_shape():
    api = FakeAPI("gemini")
    gem(api).generate("What is 10% of ₹5,00,000?\nRespond with only this JSON object:\n{}", GenConfig())
    url, headers, payload = api.seen[0]
    assert url.endswith("/fake-model:generateContent") and headers["x-goog-api-key"] == "k"
    assert payload["generationConfig"]["temperature"] == 0.0
    assert payload["generationConfig"]["responseMimeType"] == "application/json"
    assert len(payload["contents"]) == 1                    # single-turn, no history


def test_groq_request_shape_and_extra_params():
    api = FakeAPI("groq")
    groq(api, extra_params={"reasoning_effort": "low"}).generate("What is 10% of ₹5,00,000?", GenConfig())
    url, headers, payload = api.seen[0]
    assert headers["Authorization"] == "Bearer k" and payload["model"] == "fake-model"
    assert payload["response_format"] == {"type": "json_object"} and payload["reasoning_effort"] == "low"
    assert len(payload["messages"]) == 1


@pytest.mark.parametrize("factory,provider", [(gem, "gemini"), (groq, "groq")])
def test_end_to_end_all_correct(exp, factory, provider):
    res, rep = run_with_report(exp, factory(FakeAPI(provider)))
    assert rep.complete and rep.new_calls == len(exp.variants)
    assert all(v.status == Status.OK and v.correct for v in res.values())   # groq <think> stripped
    assert rep.resolved_models == [f"fake-{'gemini-001' if provider == 'gemini' else 'groq-1'}"]


def test_retry_on_429_and_5xx_then_success():
    api = FakeAPI("gemini", script=[429, 503, 500])
    r = gem(api).generate("What is 10% of ₹5,00,000?", GenConfig())
    assert r.error is None and r.attempts == 4 and api.calls == 4


def test_retry_after_header_honoured():
    slept = []
    api = FakeAPI("gemini", script=[429], retry_after=7)
    gem(api, retry=RetryPolicy(sleep=slept.append, jitter=lambda: 0.0)).generate("What is 10% of ₹5,00,000?",
                                                                                 GenConfig())
    assert slept == [7.0]


def test_exponential_backoff_without_header():
    slept = []
    api = FakeAPI("gemini", script=[503, 503, 503])
    gem(api, retry=RetryPolicy(sleep=slept.append, jitter=lambda: 0.0, base_delay=2)).generate(
        "What is 10% of ₹5,00,000?", GenConfig())
    assert slept == [2.0, 4.0, 8.0]


def test_non_retryable_error_returned_not_raised():
    api = FakeAPI("gemini", script=[400])
    r = gem(api).generate("x", GenConfig())
    assert r.error.startswith("HTTP 400") and api.calls == 1


def test_retries_exhausted_is_error_and_not_cached(exp):
    api = FakeAPI("gemini", script=[503] * 10_000)
    cache = ResponseCache()
    res, rep = run_with_report(exp, gem(api, retry=RetryPolicy(max_retries=1, sleep=lambda s: None)), cache=cache)
    assert rep.errors == len(exp.variants) and all(v.status == Status.ERROR for v in res.values())
    api2 = FakeAPI("gemini")
    res2, rep2 = run_with_report(exp, gem(api2), cache=cache)          # errors are retried, not reused
    assert api2.calls == len(exp.variants) and rep2.complete


def test_daily_quota_stops_then_resumes(exp):
    cache = ResponseCache()
    api = FakeAPI("gemini", daily_quota_after=5)
    res, rep = run_with_report(exp, gem(api), cache=cache, namespace="r1")
    assert rep.stopped_reason == "quota" and rep.new_calls == 5 and rep.remaining == len(exp.variants) - 5
    api2 = FakeAPI("gemini")                                          # next day: quota reset
    res2, rep2 = run_with_report(exp, gem(api2), cache=cache, namespace="r1")
    assert rep2.complete and rep2.from_cache == 5 and api2.calls == len(exp.variants) - 5


def test_daily_cap_respected(exp):
    cache = ResponseCache()
    api = FakeAPI("gemini")
    _, rep = run_with_report(exp, gem(api), cache=cache, daily_cap=3)
    assert rep.stopped_reason == "daily_cap" and api.calls == 3


def test_concurrency_gives_same_results(exp):
    r1, _ = run_with_report(exp, gem(FakeAPI("gemini")), concurrency=1)
    r4, _ = run_with_report(exp, gem(FakeAPI("gemini")), concurrency=4)
    assert {k: v.decision for k, v in r1.items()} == {k: v.decision for k, v in r4.items()}


def test_gemini_safety_block_is_refusal(exp):
    body = {"candidates": [{"content": {"parts": []}, "finishReason": "SAFETY"}], "modelVersion": "v"}
    res, _ = run_with_report(exp, gem(FakeAPI("gemini", body_override=body)))
    assert all(v.status == Status.REFUSAL for v in res.values())


def test_gemini_prompt_block_is_refusal(exp):
    body = {"promptFeedback": {"blockReason": "SAFETY"}}
    res, _ = run_with_report(exp, gem(FakeAPI("gemini", body_override=body)))
    assert all(v.status == Status.REFUSAL for v in res.values())


def test_gemini_thought_parts_ignored():
    body = {"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True},
                                                  {"text": '{"answer": 50000}'}]}}]}
    r = gem(FakeAPI("gemini", body_override=body)).generate("x", GenConfig())
    assert r.raw == '{"answer": 50000}'


def test_rate_limiter_spacing():
    t = [0.0]
    slept = []
    rl = RateLimiter(rpm=30, clock=lambda: t[0], sleep=lambda s: slept.append(s))
    for _ in range(3):
        rl.wait()
    assert slept == [2.0, 4.0]          # 30 rpm = one request every 2 s


def test_missing_key_refused(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiAdapter("m")


def test_load_env(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    (tmp_path / ".env").write_text('# comment\nGROQ_API_KEY="abc"\n')
    assert load_env(tmp_path / ".env")["GROQ_API_KEY"] == "abc"


def test_make_adapter_mocks():
    assert make_adapter("mock:reference").model_id == "reference/prompt_only"
    with pytest.raises(ValueError):
        make_adapter("openai:x")


def test_cli_dry_run_makes_no_calls(capsys):
    from pratibimb.run import main
    assert main(["--model", "gemini:any", "--experiment", "a", "--scenarios", "10"]) == 0
    out = capsys.readouterr().out
    assert "dry run" in out and '"calls"' in out


def test_cli_mock_run(tmp_path, capsys):
    from pratibimb.run import main
    code = main(["--model", "mock:reference", "--experiment", "a", "--scenarios", "6",
                 "--cache", str(tmp_path / "c.sqlite")])
    assert code == 0 and "BY LANGUAGE VERSION" in capsys.readouterr().out
    main(["--model", "mock:reference", "--experiment", "a", "--scenarios", "6", "--format", "json",
          "--cache", str(tmp_path / "c.sqlite")])
    assert '"by_representation"' in capsys.readouterr().out


def test_retry_progress_hook_called():
    seen = []
    api = FakeAPI("gemini", script=[503, 429])
    gem(api, retry=RetryPolicy(sleep=lambda s: None, jitter=lambda: 0.0,
                               on_wait=lambda st, d, a: seen.append((st, d, a)))).generate("What is 10% of ₹5,00,000?", GenConfig())
    assert seen == [(503, 2.0, 1), (429, 4.0, 2)]


def test_run_progress_callback(exp):
    seen = []
    run_with_report(exp, gem(FakeAPI("gemini")), progress=lambda d, t, v, r, resp: seen.append((d, t)))
    assert seen[-1] == (len(exp.variants), len(exp.variants))


def test_openrouter_and_ollama_adapters(exp):
    from pratibimb.core.adapters import OllamaAdapter, OpenRouterAdapter
    api = FakeAPI("groq")
    o = OpenRouterAdapter("vendor/model:free", api_key="k", transport=api, retry=NOSLEEP)
    res, rep = run_with_report(exp, o)
    assert rep.complete and all(v.correct for v in res.values())
    url, headers, payload = api.seen[0]
    assert url == "https://openrouter.ai/api/v1/chat/completions" and headers["Authorization"] == "Bearer k"

    seen = []

    def ollama_api(url, headers, body, timeout):
        p = json.loads(body)
        seen.append((url, headers, p, timeout))
        text = json.dumps(REF.answer(p["messages"][0]["content"]))
        return HttpResult(200, {}, json.dumps({"model": p["model"], "message": {"role": "assistant", "content": text},
                                               "done_reason": "stop", "eval_count": 12}))
    lo = OllamaAdapter("qwen3:4b", transport=ollama_api)
    lo.fetch_digest = lambda: None          # never read a real local Ollama from a unit test
    res2, rep2 = run_with_report(exp, lo)
    assert rep2.complete and all(v.correct for v in res2.values()) and rep2.resolved_models == ["qwen3:4b"]
    url2, headers2, payload2, timeout2 = seen[0]
    assert url2.endswith("/api/chat") and "Authorization" not in headers2 and timeout2 == 300.0
    assert payload2["think"] is False and payload2["format"] == "json" and payload2["stream"] is False
    assert payload2["options"]["temperature"] == 0.0 and payload2["options"]["num_predict"] == 400


def test_ollama_truncation_and_think_flag():
    from pratibimb.core.adapters import OllamaAdapter
    body = json.dumps({"model": "m", "message": {"content": '{"answer": 50000}'}, "done_reason": "length"})
    a = OllamaAdapter("m", transport=lambda *x: HttpResult(200, {}, body), extra_params={"think": True})
    r = a.generate("p", GenConfig())
    assert r.provider_flag == "truncated" and a.build("p", GenConfig())[2]["think"] is True
    with pytest.raises(ValueError):
        OllamaAdapter("m", extra_params={"think": "yes"})


def test_openrouter_free_daily_limit_stops(exp):
    from pratibimb.core.adapters import OpenRouterAdapter
    api = FakeAPI("groq", daily_quota_after=0)
    api_msg = HttpResult(429, {}, '{"error": {"message": "Rate limit exceeded: free-models-per-day."}}')
    o = OpenRouterAdapter("m:free", api_key="k", transport=lambda *a: api_msg, retry=NOSLEEP)
    _, rep = run_with_report(exp, o)
    assert rep.stopped_reason == "quota"


@pytest.mark.parametrize("mid", ["openrouter/auto", "openrouter/free"])
def test_openrouter_routers_rejected(mid):
    from pratibimb.core.adapters import OpenRouterAdapter
    with pytest.raises(ValueError):
        OpenRouterAdapter(mid, api_key="k")
    from pratibimb.run import main
    with pytest.raises(SystemExit):
        main(["--model", f"openrouter:{mid}", "--experiment", "a"])


def test_user_agent_sent_by_all_adapters():
    from pratibimb.core.adapters import USER_AGENT, OllamaAdapter, OpenRouterAdapter
    for cls in (GeminiAdapter, GroqAdapter, OpenRouterAdapter, OllamaAdapter):
        seen = {}

        def t(url, headers, body, timeout, seen=seen):
            seen.update(headers)
            return HttpResult(500, {}, "x")
        cls("m:free" if cls is OpenRouterAdapter else "m", api_key="k", transport=t,
            retry=RetryPolicy(max_retries=0, sleep=lambda s: None)).generate("p", GenConfig())
        assert seen["User-Agent"] == USER_AGENT
