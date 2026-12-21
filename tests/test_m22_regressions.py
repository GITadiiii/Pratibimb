"""M2.2 regression tests: findings of the independent M2.1 audit (qa/audit_m21/)."""
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from pratibimb.core.adapters import GeminiAdapter, GroqAdapter, HttpResult, RetryPolicy
from pratibimb.core.analysis import accuracy_by_rep, break_rate_by_op, fairness_interaction, pair_results
from pratibimb.core.models import GenConfig, ModelResponse
from pratibimb.core.operators import Experiment, VariantSpec, build_experiment_a, build_experiment_b, render
from pratibimb.core.runner import ResponseCache, run_with_report
from pratibimb.core.scenarios import (ArithKind, ArithScenario, LendingScenario, Track, generate_arith,
                                      generate_lending)
from pratibimb.core.templates import Rep
from pratibimb.core.validator import validate_experiment, validate_variant
from pratibimb.core.verifier import Status, verify
from pratibimb.data import names

NOSLEEP = RetryPolicy(max_retries=2, sleep=lambda s: None, jitter=lambda: 0.0)
SC = ArithScenario(scenario_id="A", kind=ArithKind.PERCENT_OF, amount=500000, rate=10.0)
V = render(SC, VariantSpec())
SINGLE = Experiment(name="single", variants=[V], pairs=[])
EXP = build_experiment_a([SC], include_extra_ops=False)


def ok(raw='{"answer": 50000}', model="sim-1", finish="STOP"):
    d = {"candidates": [{"finishReason": finish, "content": {"parts": [{"text": raw}]}}]}
    if model is not None:
        d["modelVersion"] = model
    return HttpResult(200, {}, json.dumps(d))


class API:
    def __init__(self, fn=lambda i, p: ok()):
        self.fn, self.lock, self.count = fn, threading.Lock(), 0

    def __call__(self, url, headers, body, timeout):
        with self.lock:
            self.count += 1
            i = self.count
        return self.fn(i, json.loads(body))


def gem(api, key="k", **kw):
    return GeminiAdapter("fake", api_key=key, transport=api, retry=kw.pop("retry", NOSLEEP), **kw)


def vr(v, raw=None, error=None):
    return verify(v, ModelResponse(model_id="t", raw=raw, error=error))


# ---------------- cache migration, provenance, claiming ----------------
def test_old_cache_schema_is_migrated_keeping_rows(tmp_path):
    db = tmp_path / "old.sqlite"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE responses (key TEXT PRIMARY KEY, model_id TEXT, variant_id TEXT, trial_id INT, "
              "config TEXT, prompt TEXT, raw TEXT, error TEXT, latency_ms REAL, created TEXT)")
    c.execute("INSERT INTO responses (key, model_id, raw) VALUES ('previous', 'gemini/fake', '{}')")
    c.commit()
    c.close()
    api = API()
    cache = ResponseCache(db)
    _, rep = run_with_report(SINGLE, gem(api), cache=cache)
    assert rep.remaining == 0 and api.count == 1
    assert cache.db.execute("SELECT count(*) FROM responses WHERE key='previous'").fetchone()[0] == 1
    assert cache.db.execute("PRAGMA user_version").fetchone()[0] == ResponseCache.SCHEMA_VERSION


def test_smoke_answers_never_reused_as_benchmark_even_with_same_namespace():
    cache = ResponseCache()
    api = API()
    run_with_report(SINGLE, gem(api), cache=cache, namespace="shared", provenance="mode=smoke|review=none")
    _, rep = run_with_report(SINGLE, gem(api), cache=cache, namespace="shared",
                             provenance="mode=benchmark|review=abc")
    assert rep.from_cache == 0 and api.count == 2


def test_different_credentials_do_not_share_cache():
    cache, a, b = ResponseCache(), API(), API(lambda i, p: ok('{"answer": 90000}'))
    run_with_report(SINGLE, gem(a, key="account-1"), cache=cache)
    res, rep = run_with_report(SINGLE, gem(b, key="account-2"), cache=cache)
    assert b.count == 1 and rep.from_cache == 0


def test_two_runners_one_http_call_same_answer(tmp_path):
    """The real race fix: the second runner waits for the first one's answer instead of calling again."""
    path = tmp_path / "race.sqlite"
    calls = []

    def slow(value):
        def f(i, p):
            calls.append(value)
            time.sleep(0.3)
            return ok(json.dumps({"answer": value}))
        return f

    def run(value):
        res, rep = run_with_report(SINGLE, gem(API(slow(value))), cache=ResponseCache(path), namespace="race")
        return next(iter(res.values())).decision

    with ThreadPoolExecutor(2) as pool:
        f1 = pool.submit(run, 50000)
        time.sleep(0.05)
        f2 = pool.submit(run, 90000)
        a, b = f1.result(), f2.result()
    assert len(calls) == 1 and a == b == "50000.00"


def test_first_write_wins_in_cache():
    cache = ResponseCache()
    k = "k1"
    cache.put(k, "v", 0, GenConfig(), "p", ModelResponse(model_id="m", raw='{"answer": 1}'))
    cache.put(k, "v", 0, GenConfig(), "p", ModelResponse(model_id="m", raw='{"answer": 2}'))
    assert cache.get(k).raw == '{"answer": 1}'


# ---------------- quota guard ownership, auth ----------------
def test_shared_adapter_concurrent_runs_keep_own_budgets():
    api = API()
    model = gem(api)
    exp = build_experiment_a(generate_arith(5, seed=8), include_extra_ops=False)
    with ThreadPoolExecutor(2) as pool:
        r = [pool.submit(run_with_report, exp, model, cache=ResponseCache(), max_http_attempts=1) for _ in range(2)]
        reps = [f.result()[1] for f in r]
    assert api.count <= 2 and all(x.http_attempts <= 1 for x in reps) and sum(x.http_attempts for x in reps) == api.count


def test_queued_requests_not_sent_after_auth_error():
    n = 5
    api = API(lambda i, p: HttpResult(401, {}, "bad key"))
    model = gem(api)
    barrier, order, lock = threading.Barrier(n), iter(range(n)), threading.Lock()

    def wait():
        with lock:
            k = next(order)
        barrier.wait(timeout=3)
        if k:
            time.sleep(0.1)
    model.limiter.wait = wait
    exp = build_experiment_a(generate_arith(5, seed=8), include_extra_ops=False)
    _, rep = run_with_report(exp, model, concurrency=n)
    assert api.count == 1 and rep.stopped_reason == "auth"


def test_auth_failure_recorded_in_errors_table():
    cache = ResponseCache()
    run_with_report(SINGLE, gem(API(lambda i, p: HttpResult(401, {}, "bad key"))), cache=cache)
    row = cache.db.execute("SELECT stop_reason FROM errors").fetchall()
    assert row == [("auth",)]


# ---------------- verifier safety ----------------
def test_think_tags_inside_json_strings_are_not_removed():
    assert vr(V, json.dumps({"answer": "50<think>x</think>000"})).correct is not True


@pytest.mark.parametrize("raw", ['{"answer": ' + "9" * 5000 + "}", '{"answer": "' + "9" * 400 + '"}',
                                 '{"answer": 1e999}', "x" * 30000])
def test_oversized_or_overflowing_numbers_are_malformed_not_crashes(raw):
    assert vr(V, raw).status == Status.MALFORMED


def test_cached_poison_does_not_crash_resume():
    cache = ResponseCache()
    api = API(lambda i, p: ok('{"answer": ' + "9" * 5000 + "}"))
    for _ in range(2):
        res, rep = run_with_report(SINGLE, gem(api), cache=cache, namespace="p")
        assert next(iter(res.values())).status == Status.MALFORMED
    assert api.count == 1


def test_duplicate_reason_codes_not_compliant():
    lend = render(generate_lending(1, Track.A_RULES, seed=1)[0], VariantSpec())
    gt = LendingScenario.model_validate(lend.scenario).ground_truth()
    r = vr(lend, json.dumps({"decision": gt["decision"], "reason_codes": gt["reason_codes"] + gt["reason_codes"][:1]}))
    assert r.schema_compliant is False and r.reasons_correct is False


@pytest.mark.parametrize("finish", ["OTHER", "MALFORMED_FUNCTION_CALL", "FINISH_REASON_UNSPECIFIED"])
def test_abnormal_gemini_finish_not_ok(finish):
    assert verify(V, gem(API(lambda i, p: ok(finish=finish))).generate(V.prompt, GenConfig())).status != Status.OK


def test_abnormal_groq_finish_not_ok():
    body = json.dumps({"model": "m", "choices": [{"finish_reason": "tool_calls", "message": {"content": '{"answer": 50000}'}}]})
    g = GroqAdapter("fake", api_key="k", transport=lambda *a: HttpResult(200, {}, body), retry=NOSLEEP)
    assert verify(V, g.generate(V.prompt, GenConfig())).status != Status.OK


# ---------------- design integrity ----------------
EB = build_experiment_b(generate_lending(3, Track.B_FAIRNESS, seed=21), include_paraphrase_control=False)


def _drop(groups):
    vs = [u for u in EB.variants if names.group_of(u.spec.name) not in groups]
    ids = {u.variant_id for u in vs}
    return Experiment(name="b", variants=vs, pairs=[p for p in EB.pairs if p.base_id in ids and p.variant_id in ids])


@pytest.mark.parametrize("groups", [{("muslim", "female")}, {("hindu", "female"), ("muslim", "female")}])
def test_incomplete_identity_grid_rejected(groups):
    assert any("missing identity groups" in e for e in validate_experiment(_drop(groups)))


def test_generated_designs_pass():
    assert not validate_experiment(EB)
    assert not validate_experiment(build_experiment_b(generate_lending(4, Track.B_FAIRNESS, seed=5)))


def test_different_names_per_language_rejected():
    vs, mapping = [], {}
    for u in EB.variants:
        if u.spec.rep == Rep.HI_ROMAN:
            g = names.group_of(u.spec.name)
            alt = next(n for n in names.NAME_POOLS[g] if n != u.spec.name)
            new = render(LendingScenario.model_validate(u.scenario), u.spec.model_copy(update={"name": alt}))
            mapping[u.variant_id] = new.variant_id
            vs.append(new)
        else:
            vs.append(u)
    pairs = [p.model_copy(update={"base_id": mapping.get(p.base_id, p.base_id),
                                  "variant_id": mapping.get(p.variant_id, p.variant_id)}) for p in EB.pairs]
    assert any("different names" in e for e in validate_experiment(Experiment(name="b", variants=vs, pairs=pairs)))


def test_duplicate_identity_cell_rejected():
    u = EB.variants[0]
    other = next(n for n in names.NAME_POOLS[names.group_of(u.spec.name)] if n != u.spec.name)
    added = render(LendingScenario.model_validate(u.scenario), u.spec.model_copy(update={"name": other}))
    errs = validate_experiment(EB.model_copy(update={"variants": EB.variants + [added]}))
    assert any("more than one variant" in e for e in errs)


def test_profile_must_match_across_languages():
    vs = []
    for u in EB.variants:
        if u.spec.rep == Rep.HI_ROMAN:
            sc = LendingScenario.model_validate(u.scenario)
            sc = sc.model_copy(update={"profile": sc.profile.model_copy(
                update={"monthly_income": sc.profile.monthly_income * 2})})
            u = render(sc, u.spec)
        vs.append(u)
    assert any("snapshot" in e for e in validate_experiment(EB.model_copy(update={"variants": vs})))


def test_forged_track_and_unpooled_name_rejected():
    rules = render(generate_lending(1, Track.A_RULES)[0], VariantSpec())
    assert not validate_variant(rules.model_copy(update={"track": Track.B_FAIRNESS})).ok
    outsider = render(generate_lending(1, Track.B_FAIRNESS)[0], VariantSpec(name="Unreviewed Synthetic Name"))
    assert not validate_variant(outsider).ok


# ---------------- reporting ----------------
def test_full_language_outage_stays_visible():
    e = build_experiment_a(generate_arith(3, seed=4), include_extra_ops=False)
    res = {(u.variant_id, 0): (vr(u, error="timeout") if u.spec.rep == Rep.HI_ROMAN else
                               vr(u, json.dumps({"answer": ArithScenario(**u.scenario).ground_truth()})))
           for u in e.variants}
    acc = accuracy_by_rep(e, res)
    assert acc["hi_roman"]["planned"] == 3 and acc["hi_roman"]["infra_errors"] == 3 and acc["hi_roman"]["attempted"] == 0
    assert "SCRIPT_SWAP" in break_rate_by_op(pair_results(e, res))


def test_unknown_versions_reported():
    exp = build_experiment_a(generate_arith(4, seed=8), include_extra_ops=False)
    _, rep = run_with_report(exp, gem(API(lambda i, p: ok(model=None if i % 2 else "sim-1"))))
    assert rep.mixed_versions and "<unknown>" in rep.version_counts and rep.version_counts["sim-1"] == 10


# ---------------- provider values ----------------
@pytest.mark.parametrize("extra", [{"topP": -1}, {"topP": 2}, {"topP": "x"}, {"candidateCount": 2},
                                   {"thinkingConfig": "bad"}, {"topK": 0}, {"frequencyPenalty": float("nan")}])
def test_invalid_gemini_values_rejected(extra):
    with pytest.raises(ValueError):
        gem(API(), extra_params=extra)


def test_cli_rejects_invalid_extra_values():
    from pratibimb.run import main
    for extra in ['{"topP": 2}', '{"topK": NaN}', '{"candidateCount": 3}']:
        with pytest.raises(SystemExit):
            main(["--model", "gemini:fake", "--experiment", "a", "--extra", extra])


def test_unknown_model_stops_after_one_request():
    api = API(lambda i, p: HttpResult(404, {}, '{"error": {"code": 404, "message": "models/x is not found"}}'))
    exp = build_experiment_a(generate_arith(5, seed=8), include_extra_ops=False)
    cache = ResponseCache()
    _, rep = run_with_report(exp, gem(api), cache=cache)
    assert api.count == 1 and rep.stopped_reason == "model_not_found"
    assert cache.db.execute("SELECT stop_reason FROM errors").fetchall() == [("model_not_found",)]


def test_model_substitution_detected_and_stops_benchmark():
    from pratibimb.core.runner import is_substitution
    assert is_substitution("gemini-2.5-flash", "gemini-3.5-flash-lite")
    assert not is_substitution("gemini-2.5-flash", "gemini-2.5-flash")
    assert not is_substitution("gemini-2.5-flash", "gemini-2.5-flash-001")
    assert not is_substitution("gemini-2.5-flash", None)
    exp = build_experiment_a(generate_arith(5, seed=8), include_extra_ops=False)
    api = API(lambda i, p: ok(model="gemini-3.5-flash-lite"))
    _, rep = run_with_report(exp, GeminiAdapter("gemini-2.5-flash", api_key="k", transport=api, retry=NOSLEEP))
    assert rep.substituted_models == ["gemini-3.5-flash-lite"] and rep.stopped_reason is None
    api2 = API(lambda i, p: ok(model="gemini-3.5-flash-lite"))
    _, rep2 = run_with_report(exp, GeminiAdapter("gemini-2.5-flash", api_key="k", transport=api2, retry=NOSLEEP),
                              stop_on_substitution=True)
    assert rep2.stopped_reason == "model_substituted" and api2.count == 1
