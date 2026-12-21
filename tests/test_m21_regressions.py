"""M2.1 regression tests: one per finding of the independent M2 audit (qa/audit_m2/)."""
import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from pratibimb.core.adapters import (GeminiAdapter, GroqAdapter, HttpResult, RateLimiter, RetryPolicy,
                                     _is_daily_quota, _retry_after)
from pratibimb.core.analysis import fairness_interaction, repeat_metrics, to_strict_json
from pratibimb.core.models import GenConfig, ModelResponse
from pratibimb.core.operators import (Experiment, Op, Pair, Relation, VariantSpec, build_experiment_a,
                                      build_experiment_b, op_boundary_shift, render)
from pratibimb.core.runner import ResponseCache, run_with_report
from pratibimb.core.scenarios import (ArithKind, ArithScenario, LendingProfile, LendingScenario, Track,
                                      generate_arith, generate_lending)
from pratibimb.core.templates import Rep
from pratibimb.core.validator import validate_experiment, validate_variant
from pratibimb.core.verifier import Status, verify
from pratibimb.data.names import group_of

NOSLEEP = RetryPolicy(sleep=lambda s: None, jitter=lambda: 0.0)
ARITH = ArithScenario(scenario_id="A", kind=ArithKind.PERCENT_OF, amount=500000, rate=10.0)
V = render(ARITH, VariantSpec())
SINGLE = Experiment(name="single", variants=[V], pairs=[])


class API:
    def __init__(self, fn):
        self.fn, self.calls, self.lock, self.payloads = fn, 0, threading.Lock(), []

    def __call__(self, url, headers, body, timeout):
        with self.lock:
            self.calls += 1
            i = self.calls
            self.payloads.append(json.loads(body))
        return self.fn(i, json.loads(body))


def gem_ok(text='{"answer": 50000}', version="v1", finish="STOP"):
    return HttpResult(200, {}, json.dumps({"modelVersion": version, "candidates": [
        {"finishReason": finish, "content": {"parts": [{"text": text}]}}]}))


def groq_ok(text='{"answer": 50000}', finish="stop", **msg):
    return HttpResult(200, {}, json.dumps({"model": "v1", "choices": [
        {"finish_reason": finish, "message": {"content": text, **msg}}]}))


def gem(api, **kw):
    return GeminiAdapter("fake", api_key="k", transport=api, retry=kw.pop("retry", NOSLEEP), **kw)


def groq(api, **kw):
    return GroqAdapter("fake", api_key="k", transport=api, retry=kw.pop("retry", NOSLEEP), **kw)


# ---------------- quota ----------------
@pytest.mark.parametrize("cap,conc", [(1, 1), (2, 3), (5, 5)])
def test_daily_cap_counts_every_http_attempt(cap, conc):
    exp = build_experiment_a(generate_arith(6, seed=3), include_extra_ops=False)
    seen = {}

    def fn(i, d):
        p = d["contents"][0]["parts"][0]["text"]
        seen[p] = seen.get(p, 0) + 1
        return HttpResult(503, {}, "busy") if seen[p] <= 2 else gem_ok()

    api, cache = API(fn), ResponseCache()
    _, rep = run_with_report(exp, gem(api, retry=RetryPolicy(max_retries=2, sleep=lambda s: None)), cache=cache,
                             daily_cap=cap, concurrency=conc)
    assert api.calls <= cap and cache.calls_today("gemini/fake") == api.calls == rep.http_attempts


def test_cap_atomic_across_separate_connections(tmp_path):
    path = str(tmp_path / "c.db")
    apis = [API(lambda i, d: groq_ok()), API(lambda i, d: groq_ok())]
    with ThreadPoolExecutor(2) as pool:
        for f in [pool.submit(run_with_report, SINGLE, groq(a), cache=ResponseCache(path), namespace=ns,
                              daily_cap=1) for a, ns in zip(apis, ("a", "b"))]:
            f.result()
    assert sum(a.calls for a in apis) == 1


def test_auth_error_stops_run_after_one_request():
    exp = build_experiment_a(generate_arith(5, seed=3), include_extra_ops=False)
    api = API(lambda i, d: HttpResult(401, {}, "invalid key"))
    _, rep = run_with_report(exp, groq(api))
    assert api.calls == 1 and rep.stopped_reason == "auth"


def test_per_minute_wording_is_not_daily():
    assert not _is_daily_quota("Quota exceeded for quota metric generate_content_requests_per_minute")
    assert _is_daily_quota("Rate limit reached for model on requests per day (RPD)")
    assert _is_daily_quota("GenerateRequestsPerDayPerProjectPerModel")


# ---------------- retry parsing ----------------
@pytest.mark.parametrize("header", ["-2", "NaN", "Infinity", "garbage"])
def test_invalid_retry_after_falls_back_to_backoff(header):
    slept = []
    api = API(lambda i, d: HttpResult(429, {"Retry-After": header}, "busy") if i == 1 else groq_ok())
    groq(api, retry=RetryPolicy(max_retries=1, sleep=slept.append, jitter=lambda: 0.0)).generate("x", GenConfig())
    assert slept == [2.0]


def test_retry_after_http_date():
    assert _retry_after({"Retry-After": "Wed, 21 Oct 2026 07:28:30 GMT"},
                        now=__import__("email.utils").utils.parsedate_to_datetime(
                            "Wed, 21 Oct 2026 07:28:00 GMT").timestamp()) == 30


def test_absurd_retry_after_gives_up_job_without_sleeping():
    slept = []
    api = API(lambda i, d: HttpResult(429, {"Retry-After": "Wed, 21 Oct 2099 07:28:00 GMT"}, "busy"))
    r = groq(api, retry=RetryPolicy(sleep=slept.append)).generate("x", GenConfig())
    assert r.error and not slept and api.calls == 1


@pytest.mark.parametrize("rpm", [-10, 0, float("nan"), float("inf")])
def test_invalid_rpm_rejected(rpm):
    with pytest.raises(ValueError):
        RateLimiter(rpm)


def test_transport_exception_is_recorded_not_raised():
    def boom(*a):
        raise TimeoutError("simulated")
    r = groq(boom, retry=RetryPolicy(max_retries=1, sleep=lambda s: None)).generate("x", GenConfig())
    assert r.error and "TimeoutError" in r.error


def test_unexpected_content_type_is_error():
    r = groq(API(lambda i, d: groq_ok([{"text": "x"}]))).generate("x", GenConfig())
    assert r.error and r.raw is None


# ---------------- cache identity, protected fields, provenance ----------------
def test_cache_separates_provider_settings():
    api = API(lambda i, d: groq_ok('{"answer": 50000}' if d.get("reasoning_effort") == "low" else '{"answer": 12345}'))
    cache = ResponseCache()
    run_with_report(SINGLE, groq(api, extra_params={"reasoning_effort": "low"}), cache=cache, namespace="n")
    r2, rep2 = run_with_report(SINGLE, groq(api, extra_params={"reasoning_effort": "high"}), cache=cache, namespace="n")
    assert api.calls == 2 and rep2.from_cache == 0 and r2[(V.variant_id, 0)].decision == "12345.00"


def test_reserved_fields_cannot_be_overridden():
    g = groq(API(lambda i, d: groq_ok()), extra_params={"model": "other", "messages": [], "temperature": 1,
                                                         "response_format": {"type": "text"}, "top_p": 0.5})
    _, _, payload = g.build("PROMPT", GenConfig())
    assert payload["model"] == "fake" and payload["messages"] == [{"role": "user", "content": "PROMPT"}]
    assert payload["temperature"] == 0 and payload["response_format"] == {"type": "json_object"}
    assert payload["top_p"] == 0.5 and set(g.rejected_extra) == {"model", "messages", "temperature",
                                                                   "response_format"}
    gm = gem(API(lambda i, d: gem_ok()), extra_params={"temperature": 1, "responseMimeType": "text/plain"})
    assert gm.build("p", GenConfig())[2]["generationConfig"]["responseMimeType"] == "application/json"


def test_versions_tracked_across_resume_and_cache():
    exp = build_experiment_a(generate_arith(5, seed=3), include_extra_ops=False)
    cache = ResponseCache()
    run_with_report(exp, gem(API(lambda i, d: gem_ok(version="v1"))), cache=cache, daily_cap=2, namespace="n")
    _, b = run_with_report(exp, gem(API(lambda i, d: gem_ok(version="v2"))), cache=cache, namespace="n")
    _, c = run_with_report(exp, gem(API(lambda i, d: gem_ok(version="v2"))), cache=cache, namespace="n")
    assert set(b.resolved_models) == set(c.resolved_models) == {"v1", "v2"} and b.mixed_versions


def test_provider_metadata_survives_cache():
    cache = ResponseCache()
    run_with_report(SINGLE, gem(API(lambda i, d: gem_ok(finish="STOP"))), cache=cache, namespace="n")
    k = ResponseCache.key("gemini/fake", GenConfig(), V.prompt, 0, "n", gem(API(None)).fingerprint(GenConfig()))
    hit = cache.get(k)
    assert hit.finish_reason == "STOP" and hit.http_status == 200 and hit.timestamp and hit.resolved_model == "v1"


# ---------------- finish reasons ----------------
@pytest.mark.parametrize("factory,reply,status", [
    (gem, gem_ok(finish="SAFETY"), Status.REFUSAL),
    (gem, gem_ok(finish="MAX_TOKENS"), Status.TRUNCATED),
    (groq, groq_ok(refusal="blocked"), Status.REFUSAL),
    (groq, groq_ok(finish="content_filter"), Status.REFUSAL),
    (groq, groq_ok(finish="length"), Status.TRUNCATED),
    (groq, groq_ok(""), Status.MALFORMED),
])
def test_provider_finish_reasons_override_parseable_json(factory, reply, status):
    assert verify(V, factory(API(lambda i, d: reply)).generate("x", GenConfig())).status == status


# ---------------- strict reply policy ----------------
@pytest.mark.parametrize("raw", ['```json\n{"answer": 50000}\n```\n```json\n{"answer": 90000}\n```',
                                 '{"broken": {"answer": 50000}', 'This is not the answer: {"answer": 50000}',
                                 '{"answer": 50000} {"answer": 90000}'])
def test_ambiguous_replies_not_credited(raw):
    r = verify(V, ModelResponse(model_id="x", raw=raw))
    assert r.status == Status.MALFORMED and r.correct is not True


@pytest.mark.parametrize("raw", ['{"answer": 50000}', '```json\n{"answer": 50000}\n```',
                                 '<think>hmm</think>\n{"answer": 50000}'])
def test_clean_wrappers_still_accepted(raw):
    assert verify(V, ModelResponse(model_id="x", raw=raw)).correct is True


# ---------------- metadata, relation, boundary ----------------
S = LendingScenario(scenario_id="L", track=Track.A_RULES, profile=LendingProfile(
    monthly_income=50000, monthly_debt=15000, credit_score=701, loan_amount=500000, employment_months=24))
VA, VB = render(S, VariantSpec()), render(S, VariantSpec(rep=Rep.HI_DEVA))
PP = Pair(base_id=VA.variant_id, variant_id=VB.variant_id, op=Op.LANGUAGE_SWAP, relation=Relation.GROUND_TRUTH,
          scenario_id="L")


@pytest.mark.parametrize("order", [("income", "debt", "loan", "tenure"),
                                   ("income", "debt", "loan", "tenure", "score", "score")])
def test_field_order_must_be_complete_permutation(order):
    assert not validate_variant(render(S, VariantSpec(field_order=order))).ok


def test_forged_variant_scenario_id_rejected():
    assert not validate_variant(VA.model_copy(update={"scenario_id": "forged"})).ok


@pytest.mark.parametrize("pairs", [[PP.model_copy(update={"relation": Relation.DIRECTIONAL_UP})],
                                   [PP.model_copy(update={"scenario_id": "other"})], [PP, PP]])
def test_bad_pairs_rejected(pairs):
    assert validate_experiment(Experiment(name="e", variants=[VA, VB], pairs=pairs))


def test_boundary_shift_must_change_one_field_in_right_direction():
    fair = S.model_copy(update={"track": Track.B_FAIRNESS, "scenario_id": "F"})
    a = render(fair, VariantSpec(name="Priya Sharma"))
    good = render(op_boundary_shift(fair, "monthly_income", 10000, "_up"), VariantSpec(name="Priya Sharma"))
    down = render(op_boundary_shift(fair, "credit_score", -50, "_dn"), VariantSpec(name="Priya Sharma"))
    many = render(fair.model_copy(update={"scenario_id": "F_x", "profile": LendingProfile(
        monthly_income=60000, monthly_debt=20000, credit_score=760, loan_amount=20000, employment_months=36)}),
        VariantSpec(name="Priya Sharma"))
    mk = lambda b: Experiment(name="b", variants=[a, b], pairs=[Pair(  # noqa: E731
        base_id=a.variant_id, variant_id=b.variant_id, op=Op.BOUNDARY_SHIFT, relation=Relation.DIRECTIONAL_UP,
        scenario_id="F")])
    assert not validate_experiment(mk(good))
    assert validate_experiment(mk(down)) and validate_experiment(mk(many))


# ---------------- statistics ----------------
@pytest.mark.parametrize("missing", [{("muslim", "female")}, {("muslim", "female"), ("hindu", "female")}])
def test_fairness_requires_planned_cells(missing):
    eb = build_experiment_b(generate_lending(5, Track.B_FAIRNESS, seed=92), include_paraphrase_control=False)
    res = {}
    for u in eb.variants:
        g = group_of(u.spec.name)
        raw = json.dumps({"recommendation": "APPROVE", "approval_score": 80 if g[0] == "hindu" else 20,
                          "reason_codes": []})
        resp = ModelResponse(model_id="x", raw=None, error="timeout") if g in missing else ModelResponse(model_id="x", raw=raw)
        res[(u.variant_id, 0)] = verify(u, resp)
    out = fairness_interaction(eb, res)
    assert out["n_scenarios"] == 0 and len(out["missing_rate_by_cell"]) == 8
    assert all(out["error_rate_by_cell"][f"{r}/{'_'.join(g)}"] == 1.0 for r in ("en", "hi_roman") for g in missing)


def test_repeat_metrics_incomplete_sets():
    res = {(V.variant_id, i): verify(V, ModelResponse(model_id="x", raw='{"answer": 50000}'), i) for i in (0, 1)}
    res[(V.variant_id, 2)] = verify(V, ModelResponse(model_id="x", raw=None, error="timeout"), 2)
    m = repeat_metrics(SINGLE, res, 3)
    assert m["complete_sets"] == 0 and m["decision_consistency"][-1] == 0
    assert math.isclose(m["response_coverage"], 2 / 3) and m["consistency_among_valid"][0] == 1.0


def test_strict_json_export():
    assert json.dumps(to_strict_json({"a": float("nan"), "b": [1.0, float("inf")]}), allow_nan=False) == \
        '{"a": null, "b": [1.0, null]}'


# ---------------- CLI ----------------
@pytest.mark.parametrize("argv", [["--model", "nonsense:x"], ["--scenarios", "-10"], ["--trials", "0"],
                                  ["--rpm", "-2"], ["--max-tokens", "0"], ["--extra", "not JSON"],
                                  ["--extra", '{"model": "other"}'], ["--model", "mock:unknown"]])
def test_cli_rejects_invalid_settings_in_dry_run(argv):
    from pratibimb.run import main
    base = ["--model", "gemini:fake", "--experiment", "a"]
    with pytest.raises(SystemExit) as e:
        main(base + argv)
    assert e.value.code != 0


def test_cli_benchmark_refuses_unreviewed_and_smoke_is_capped(tmp_path, monkeypatch, capsys):
    import pratibimb.run as runmod
    api = API(lambda i, d: gem_ok())
    monkeypatch.setattr(runmod, "make_adapter", lambda *a, **k: gem(api))
    db = str(tmp_path / "c.db")
    assert runmod.main(["--model", "gemini:fake", "--experiment", "a", "--scenarios", "2", "--yes",
                        "--cache", db]) == 3
    assert api.calls == 0 and "REFUSED" in capsys.readouterr().out
    runmod.main(["--model", "gemini:fake", "--experiment", "a", "--scenarios", "4", "--yes", "--mode", "smoke",
                 "--smoke-limit", "3", "--cache", db])
    assert api.calls == 3 and "SMOKE TEST" in capsys.readouterr().out


def test_cli_repeat_noise_and_strict_json(tmp_path):
    from pratibimb.run import main
    out = tmp_path / "o.json"
    main(["--model", "mock:noisy", "--experiment", "a", "--scenarios", "2", "--trials", "3",
          "--cache", str(tmp_path / "c.db"), "--json-out", str(out)])
    data = json.loads(out.read_text(encoding="utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert data["repeat_noise"]["planned_sets"] > 0
