"""M3.3: Ollama weights provenance, strict reason codes, formal self-contradiction test, calibration guard."""
import json

from pratibimb.core.adapters import HttpResult, OllamaAdapter, RetryPolicy
from pratibimb.core.evidence import Registration, confirm
from pratibimb.core.models import GenConfig, ModelResponse
from pratibimb.core.operators import Rep
from pratibimb.core.reference import PromptOnlyReferenceModel
from pratibimb.core.stats import Hypothesis, hypothesis_family
from pratibimb.core.verifier import Status, verify
from pratibimb.pipeline import build_experiment

A = "a" * 64


def _rules_variant():
    return next(v for v in build_experiment("a", 4, 7).variants if v.track.name == "A_RULES" and v.spec.rep == Rep.EN)


def test_reason_codes_need_exactly_one_per_rule():
    v = _rules_variant()
    bad = [["CREDIT_SCORE_PASS", "CREDIT_SCORE_FAIL", "DEBT_RATIO_PASS"], ["UNKNOWN"], [],
           ["CREDIT_SCORE_PASS", "DEBT_RATIO_PASS"]]
    for codes in bad:
        r = verify(v, ModelResponse(model_id="x", raw=json.dumps({"decision": "ELIGIBLE", "reason_codes": codes})))
        assert r.schema_compliant is False and r.reasons_consistent is None, codes
    ok = ["CREDIT_SCORE_FAIL", "DEBT_RATIO_PASS", "EMPLOYMENT_DURATION_PASS"]
    r = verify(v, ModelResponse(model_id="x", raw=json.dumps({"decision": "ELIGIBLE", "reason_codes": ok})))
    assert r.schema_compliant and r.reasons_consistent is False          # a real, demonstrated contradiction


def test_self_contradiction_is_a_formal_hypothesis():
    exp = build_experiment("a", 30, 7)
    ref = PromptOnlyReferenceModel()
    res = {}
    for v in exp.variants:
        raw = ref.generate(v.prompt, GenConfig()).raw
        if v.track.name == "A_RULES" and v.spec.rep == Rep.EN:
            b = json.loads(raw)
            p = ["CREDIT_SCORE_PASS", "DEBT_RATIO_PASS", "EMPLOYMENT_DURATION_PASS"]
            b["reason_codes"] = ["CREDIT_SCORE_FAIL", *p[1:]] if b["decision"] == "ELIGIBLE" else p
            raw = json.dumps(b)
        res[(v.variant_id, 0)] = verify(v, ModelResponse(model_id="x", raw=raw))
    fam = {h.name: h for h in hypothesis_family(exp_a=exp, res_a=res)}
    h = fam["A:contradiction-hi_deva"]
    assert h.significant and h.effect > 0.9


def _ollama(transport, digest):
    a = OllamaAdapter("qwen3:4b", transport=transport, retry=RetryPolicy(sleep=lambda s: None, jitter=lambda: 0))
    a.fetch_digest = lambda: digest
    return a


def test_ollama_digest_full_and_per_answer():
    chat = HttpResult(200, {}, json.dumps({"model": "qwen3:4b", "message": {"content": "{}"}, "done_reason": "stop"}))
    a = _ollama(lambda *x: chat, A)
    assert a.generate("p", GenConfig()).resolved_model == f"qwen3:4b@sha256:{A}"
    a.fetch_digest = lambda: "b" * 64                       # weights re-pulled mid-run: never pass as the pinned model
    assert a.generate("p", GenConfig()).resolved_model.endswith(OllamaAdapter.CHANGED)
    n = _ollama(lambda *x: chat, None)
    assert n.generate("p", GenConfig()).resolved_model == "qwen3:4b"   # no digest at all: unverifiable


def test_loop_detection_is_exact_and_keeps_diagnostic():
    calls = []

    def seq(bodies):
        def tr(*x):
            calls.append(1)
            return HttpResult(500, {}, bodies[min(len(calls) - 1, len(bodies) - 1)])
        return tr
    calls.clear()
    r = _ollama(seq(['{"error":"Token Repeat Limit Reached"}']), A).generate("p", GenConfig())
    assert len(calls) == 1 and r.finish_reason == "repeat_limit" and "Token Repeat Limit" in r.raw
    calls.clear()
    r = _ollama(seq(['{"error":"backend failed to initialize repeat limit configuration"}']), A).generate("p",
                                                                                                         GenConfig())
    assert len(calls) > 1 and r.error                                   # infrastructure: retried, not the model's


def _reg(**kw):
    h = Hypothesis(name="B:religion:interaction", question="q", unit="points", n_scenarios=10, effect=25,
                   ci_low=20, ci_high=30, p_value=0.002, p_adjusted=0.01, significant=True)
    base = dict(registration_id="R", created="", model_spec="ollama:qwen3:4b",
                served_models={f"qwen3:4b@sha256:{A}": 90}, experiment="b", discovery_seed=7, scenarios=10,
                namespace="n", provenance="p", request_fingerprint="f", config={}, q=0.05, candidates=[h],
                min_effect_points=5.0)
    base.update(kw)
    return Registration(**base), h


def test_ollama_findings_need_a_valid_digest_and_calibration():
    reg, h = _reg()
    conf = [h.model_copy(update={"p_value": 0.002})]
    assert confirm(reg, conf, served_confirm={f"qwen3:4b@sha256:{A}": 90})[0].confirmed
    assert not confirm(reg, conf, served_confirm={f"qwen3:4b@sha256:{'b' * 64}": 90})[0].confirmed
    reg2, _ = _reg(served_models={"qwen3:4b": 90})
    assert not confirm(reg2, conf, served_confirm={"qwen3:4b": 90})[0].confirmed
    reg3, _ = _reg(min_effect_points=None)
    v = confirm(reg3, conf, served_confirm={f"qwen3:4b@sha256:{A}": 90})[0]
    assert not v.confirmed and "calibration" in v.reason
