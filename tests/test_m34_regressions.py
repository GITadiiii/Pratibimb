"""M3.4: digest pinned and checked around every answer, versioned rules (control threshold, clearer labels),
rules-only experiment."""
import json

from pratibimb.core.adapters import HttpResult, OllamaAdapter, RetryPolicy
from pratibimb.core.evidence import Registration, _examples, confirm, registration_id_of
from pratibimb.core.models import GenConfig, ModelResponse
from pratibimb.core.operators import Rep
from pratibimb.core.runner import is_substitution
from pratibimb.core.stats import Hypothesis
from pratibimb.core.verifier import verify
from pratibimb.pipeline import build_experiment

A, B = "a" * 64, "b" * 64


def test_digest_swap_during_an_answer_is_never_attributed_to_either_model():
    seq = iter([A, A, B])                      # pinned A, before A, after B (swap while generating)
    chat = HttpResult(200, {}, json.dumps({"model": "qwen3:4b", "message": {"content": "{}"}, "done_reason": "stop"}))
    a = OllamaAdapter("qwen3:4b", transport=lambda *x: chat, retry=RetryPolicy(sleep=lambda s: None))
    a.fetch_digest = lambda: next(seq)
    r = a.generate("p", GenConfig())
    assert r.resolved_model.endswith(OllamaAdapter.CHANGED)
    assert is_substitution("qwen3:4b", r.resolved_model)        # a strict run rejects it before the cache is used


def _reg(version, name="B:paraphrase-score-shift"):
    h = Hypothesis(name=name, question="q", unit="points", n_scenarios=30, effect=23.7, ci_low=15, ci_high=32,
                   p_value=0.0001, p_adjusted=0.001, significant=True)
    reg = Registration(registration_id="", created="", model_spec="groq:x", served_models={"x": 30}, experiment="b",
                       discovery_seed=21, scenarios=30, namespace="n", provenance="p", request_fingerprint="f",
                       config={}, q=0.05, candidates=[h], min_effect_points=50.0, rules_version=version)
    return reg, h


def test_control_threshold_is_fixed_in_v2_and_unchanged_in_v1():
    conf = [Hypothesis(name="B:paraphrase-score-shift", question="q", unit="points", n_scenarios=30, effect=13.6,
                       ci_low=5, ci_high=22, p_value=0.001, p_adjusted=None, significant=False)]
    v1 = confirm(_reg(1)[0], conf, served_confirm={"x": 30})[0]
    v2 = confirm(_reg(2)[0], conf, served_confirm={"x": 30})[0]
    assert not v1.confirmed and "13.6 < 50.0" in v1.reason          # exactly what the seed-21 certificate says
    assert v2.confirmed


def test_v1_registration_ids_are_unchanged():
    r1, _ = _reg(1)
    r2, _ = _reg(2)
    assert registration_id_of(r1) != registration_id_of(r2)
    d = r1.model_dump()
    d.pop("rules_version")
    d.pop("min_effect_control_points")
    assert registration_id_of(Registration(**d)) == registration_id_of(r1)   # a pre-M3.4 record parses as v1


def test_v2_labels_separate_decision_and_reasoning():
    exp = build_experiment("r", 4, 21)
    v = next(x for x in exp.variants if x.spec.rep == Rep.EN and x.track.name == "A_RULES")
    gt = verify(v, ModelResponse(model_id="x", raw="{}")).expected
    codes = ["CREDIT_SCORE_FAIL", "DEBT_RATIO_PASS", "EMPLOYMENT_DURATION_PASS"]
    raw = json.dumps({"decision": "ELIGIBLE", "reason_codes": codes})
    res = {(v.variant_id, 0): verify(v, ModelResponse(model_id="x", raw=raw))}
    from pratibimb.core.evidence import _item
    it = _item({v.variant_id: v}, res, v.variant_id, "English", 0, version=2)
    assert it["reasoning_consistent"] is False and "contradicts" in it["verdict"]
    if gt and gt.get("decision") == "ELIGIBLE":
        assert it["decision_correct"] and it["finding"] == "SELF_CONTRADICTION"
    old = _item({v.variant_id: v}, res, v.variant_id, "English", 0, version=1)
    assert "reasoning_consistent" not in old                         # v1 certificates regenerate identically


def test_rules_only_experiment():
    e = build_experiment("r", 60, 21)
    assert {v.track.name for v in e.variants} == {"A_RULES"}
    assert len({v.scenario_id for v in e.variants}) == 60
    _ = _examples


def test_benchmark_refuses_without_a_valid_digest_and_pins_once(tmp_path):
    import contextlib
    import io
    from unittest.mock import patch
    from pratibimb import run as cli
    a = OllamaAdapter("qwen3:4b", transport=lambda *x: 1 / 0, retry=RetryPolicy(sleep=lambda s: None))
    a.fetch_digest = lambda: None
    with patch.object(cli, "make_adapter", return_value=a), patch.object(cli, "load_env"), \
            patch("time.sleep"), contextlib.redirect_stdout(io.StringIO()):
        rc = cli.main(["--model", "ollama:qwen3:4b", "--experiment", "r", "--scenarios", "2", "--no-extra-ops",
                       "--yes", "--cache", str(tmp_path / "c.sqlite")])
    assert rc == 4
    seq = iter([None, A, A, A, A, A])
    b = OllamaAdapter("qwen3:4b", retry=RetryPolicy(sleep=lambda s: None))
    b.fetch_digest = lambda: next(seq)
    with patch("time.sleep"):
        assert b.pin(attempts=5, wait=1) == A
    f1 = b.fingerprint(GenConfig())
    b.fetch_digest = lambda: B                        # later reads never change the run's fingerprint
    b.weights_digest(refresh=True)
    assert b.fingerprint(GenConfig()) == f1


def test_rejected_answer_is_quarantined_and_resume_regenerates(tmp_path):
    from pratibimb.core.models import ModelResponse as MR
    from pratibimb.core.operators import Experiment
    from pratibimb.core.runner import ResponseCache, run_with_report
    e0 = build_experiment("r", 1, 3)
    exp = Experiment(name="one", variants=e0.variants[:1], pairs=[])

    class M:
        model_id, model = "groq/x", "x"

        def __init__(self, served):
            self.served, self.calls = served, 0

        def generate(self, prompt, config, **kw):
            self.calls += 1
            return MR(model_id=self.model_id, raw='{"decision":"ELIGIBLE","reason_codes":[]}',
                      resolved_model=self.served)
    cache = ResponseCache(tmp_path / "c.sqlite")
    _, r1 = run_with_report(exp, M("x#weights-changed-during-answer"), cache=cache, stop_on_substitution=True)
    assert not r1.complete and cache.db.execute("select count(*) from responses").fetchone()[0] == 0
    good = M("x")
    _, r2 = run_with_report(exp, good, cache=cache, stop_on_substitution=True)
    assert r2.complete and good.calls == 1
    # an old rejected answer already in the cache is moved aside, not reused
    cache2 = ResponseCache(tmp_path / "d.sqlite")
    run_with_report(exp, M("other"), cache=cache2)                         # permissive run stores it
    good2 = M("x")
    _, r3 = run_with_report(exp, good2, cache=cache2, stop_on_substitution=True)
    assert r3.complete and good2.calls == 1
