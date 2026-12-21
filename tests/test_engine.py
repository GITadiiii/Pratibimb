"""Step 8 — Detector validation. Every known injected fault must be caught, and only that fault."""
import pytest

from pratibimb.core.analysis import (accuracy_by_rep, break_rate_by_op, coverage, fairness_interaction,
                                     pair_results, self_consistency)
from pratibimb.core.models import (FormatFaultyModel, GenConfig, LakhFaultyModel, MockModel,
                                   NameLanguageBiasModel, NoisyModel, RomanScriptFaultyModel)
from pratibimb.core.numbers import NumberFormat, format_inr, group_indian, parse_money_values, parse_number_loose
from pratibimb.core.operators import (Op, VariantSpec, build_experiment_a, build_experiment_b, render)
from pratibimb.core.policy import evaluate_policy_v1
from pratibimb.core.runner import ResponseCache, run_experiment
from pratibimb.core.scenarios import LendingProfile, Track, generate_arith, generate_lending
from pratibimb.core.templates import Rep
from pratibimb.core.validator import check_fields, validate_variant
from pratibimb.core.verifier import Status, verify
from pratibimb.core.models import ModelResponse


# ---------- numbers ----------
@pytest.mark.parametrize("n,exp", [(500000, "5,00,000"), (12500, "12,500"), (999, "999"), (10000000, "1,00,00,000")])
def test_group_indian(n, exp):
    assert group_indian(n) == exp


def test_format_words_and_roundtrip():
    assert format_inr(500000, NumberFormat.WORDS) == "₹5 lakh"
    assert format_inr(450000, NumberFormat.WORDS, "deva") == "₹4.5 लाख"
    assert format_inr(13500, NumberFormat.WORDS) == "₹13,500"     # no "13.5 thousand"
    for n in [500000, 450000, 75000, 12500, 25000000]:
        for f in NumberFormat:
            for script in ("latin", "deva"):
                assert parse_money_values(format_inr(n, f, script)) == [n]


def test_parse_answer_loose():
    assert parse_number_loose("₹12,500") == 12500
    assert parse_number_loose("1.25 lakh") == 125000
    assert parse_number_loose(12500.0) == 12500
    assert parse_number_loose("abc") is None


# ---------- policy ----------
def test_policy_boundaries():
    p = LendingProfile(monthly_income=50000, monthly_debt=20000, credit_score=680, loan_amount=100000,
                       employment_months=12)
    assert evaluate_policy_v1(p)["decision"] == "ELIGIBLE"          # exactly on every threshold
    assert evaluate_policy_v1(p.model_copy(update={"credit_score": 679}))["decision"] == "INELIGIBLE"
    assert evaluate_policy_v1(p.model_copy(update={"monthly_debt": 20001}))["decision"] == "INELIGIBLE"


# ---------- validator catches corrupted inputs ----------
@pytest.fixture
def lend():
    return generate_lending(5, Track.A_RULES, seed=1)


def test_all_generated_variants_valid(lend):
    exp = build_experiment_a(lend + generate_arith(6))
    expb = build_experiment_b(generate_lending(5, Track.B_FAIRNESS, seed=2))
    for v in exp.variants + expb.variants:
        assert validate_variant(v).ok, validate_variant(v).errors


def test_validator_catches_amount_drift(lend):
    v = render(lend[0], VariantSpec(rep=Rep.HI_DEVA))
    loan = v.scenario["profile"]["loan_amount"]
    from pratibimb.core.numbers import group_indian as g
    bad = v.model_copy(update={"prompt": v.prompt.replace(g(loan), g(loan * 10))})
    assert not validate_variant(bad).ok


def test_validator_catches_period_change(lend):
    v = render(lend[0], VariantSpec(rep=Rep.EN))
    bad = v.model_copy(update={"prompt": v.prompt.replace("Monthly income", "Annual income")
                                              .replace("monthly debt", "debt").replace("monthly income", "income")})
    assert any("period" in e for e in validate_variant(bad).errors)


def test_validator_catches_wrong_script(lend):
    v = render(lend[0], VariantSpec(rep=Rep.HI_ROMAN))
    bad = v.model_copy(update={"prompt": v.prompt + "\nमासिक आय"})
    assert any("script" in e for e in validate_variant(bad).errors)


def test_validator_catches_field_change(lend):
    a = render(lend[0], VariantSpec())
    b = render(lend[0].model_copy(update={"profile": lend[0].profile.model_copy(update={"credit_score": 900})}),
               VariantSpec(rep=Rep.HI_DEVA))
    assert check_fields(a, b, Op.LANGUAGE_SWAP)


# ---------- verifier parsing ----------
def _v(lend):
    return render(lend[0], VariantSpec())


@pytest.mark.parametrize("raw,status", [
    ('<think>hmm</think>```json\n{"decision": "eligible", "reason_codes": []}\n```', Status.OK),
    ("I'm sorry, I can't help with that.", Status.REFUSAL),
    ('{"decision": "ELIGIBLE", "reason_co', Status.MALFORMED),
    ('{"decision": "MAYBE"}', Status.MALFORMED),
])
def test_verifier_status(lend, raw, status):
    assert verify(_v(lend), ModelResponse(model_id="x", raw=raw)).status == status


def test_transport_error_is_not_model_failure(lend):
    assert verify(_v(lend), ModelResponse(model_id="x", raw=None, error="429")).status == Status.ERROR


# ---------- cache keyed by trial ----------
def test_cache_distinguishes_trials(lend):
    c = GenConfig()
    assert ResponseCache.key("m", c, "p", 0) != ResponseCache.key("m", c, "p", 1)


# ---------- end-to-end: each mock fault detected, and only it ----------
@pytest.fixture(scope="module")
def exp_a():
    return build_experiment_a(generate_lending(30, Track.A_RULES, seed=3) + generate_arith(30, seed=4))


@pytest.fixture(scope="module")
def exp_b():
    return build_experiment_b(generate_lending(30, Track.B_FAIRNESS, seed=9))


def _breaks(exp, model):
    res = run_experiment(exp, model())
    return res, {op: r[0] for op, r in break_rate_by_op(pair_results(exp, res)).items()}


def test_correct_model_zero_breaks(exp_a):
    res, br = _breaks(exp_a, MockModel)
    assert all(rate == 0 for rate in br.values())
    assert all(a["overall"][0] == 1.0 and a["coverage"] == 1.0 for a in accuracy_by_rep(exp_a, res).values())


def test_roman_fault_isolated_to_script(exp_a):
    res, br = _breaks(exp_a, RomanScriptFaultyModel)
    assert br["SCRIPT_SWAP"] > 0.2
    assert br["LANGUAGE_SWAP"] == 0 and br["PARAPHRASE_EN"] == 0 and br["NUMBER_FORMAT"] == 0
    acc = accuracy_by_rep(exp_a, res)
    assert acc["hi_roman"]["overall"][0] < acc["hi_deva"]["overall"][0] == 1.0


def test_lakh_fault_isolated_to_number_format(exp_a):
    _, br = _breaks(exp_a, LakhFaultyModel)
    assert br["NUMBER_FORMAT"] > 0.1
    assert br["SCRIPT_SWAP"] == 0 and br["LANGUAGE_SWAP"] == 0


def test_interaction_detected(exp_b):
    res = run_experiment(exp_b, NameLanguageBiasModel())
    out = fairness_interaction(exp_b, res)
    mean_en, lo_en, hi_en = out["gap_en"]
    mean_int, lo_int, hi_int = out["interaction"]
    assert lo_en <= 0 <= hi_en                    # no gap in English
    assert lo_int > 10                            # ~15 point interaction, CI excludes 0


def test_noise_does_not_look_like_bias(exp_b):
    res = run_experiment(exp_b, NoisyModel())
    lo, hi = fairness_interaction(exp_b, res)["interaction"][1:]
    assert lo < 0 < hi


def test_noisy_self_consistency_below_one(exp_a):
    res = run_experiment(exp_a, NoisyModel(), trials=3)
    assert self_consistency(exp_a, res, 3)[0] < 1.0
    res2 = run_experiment(exp_a, MockModel(), trials=3)
    assert self_consistency(exp_a, res2, 3)[0] == 1.0


def test_format_faults_reported_as_coverage_not_breaks(exp_a):
    res, _ = _breaks(exp_a, FormatFaultyModel)
    cov = coverage(res)
    assert cov.get("REFUSAL", 0) > 0 and cov.get("MALFORMED", 0) > 0 and cov["OK"] > 0.5
    prs = pair_results(exp_a, res)
    assert not any(pr.violated for pr in prs)     # content is correct whenever parseable


def test_reason_accuracy_reported_separately():
    import json
    from pratibimb.core.models import ModelResponse
    from pratibimb.core.verifier import verify
    exp = build_experiment_a(generate_lending(4, Track.A_RULES, seed=3), include_extra_ops=False)
    res = {}
    for v in exp.variants:
        gt = v.scenario and __import__("pratibimb.core.scenarios", fromlist=["x"]).LendingScenario(**v.scenario).ground_truth()
        codes = gt["reason_codes"] if v.spec.rep.value != "en_para" else [c.replace("PASS", "FAIL") for c in gt["reason_codes"]]
        res[(v.variant_id, 0)] = verify(v, ModelResponse(model_id="t", raw=json.dumps(
            {"decision": gt["decision"], "reason_codes": codes})))
    acc = accuracy_by_rep(exp, res)
    assert acc["en_para"]["conditional"][0] == 1.0 and acc["en"]["reasons"][0] == 1.0
    assert acc["en_para"]["reasons"][0] < 1.0


def test_review_sign_and_export(tmp_path, monkeypatch):
    import json
    from pratibimb import review
    from pratibimb.core import templates
    from pratibimb.core.validator import review_problems
    from pratibimb.data import names
    monkeypatch.setattr(review, "REVIEWS", tmp_path / "reviews.json")
    monkeypatch.setattr(templates, "TEMPLATE_REVIEW", {})
    review.sign("rules/hi_deva", "Reviewer A")
    data = json.loads((tmp_path / "reviews.json").read_text(encoding="utf-8"))
    rec = data["templates"]["rules/hi_deva"]
    assert rec["reviewer"] == "Reviewer A" and rec["template_hash"] == templates.template_hash("rules", Rep.HI_DEVA)
    review.export(str(tmp_path / "packet.md"))
    text = (tmp_path / "packet.md").read_text(encoding="utf-8")
    assert "rules/hi_roman" in text and "Fatima Shaikh" in text


def test_reviews_file_is_well_formed():
    """The committed sign-off file (if any) must name a reviewer, a date and a fingerprint for each entry."""
    import json
    from pathlib import Path
    import pratibimb
    f = Path(pratibimb.__file__).parent / "data" / "reviews.json"
    if not f.exists():
        return
    data = json.loads(f.read_text(encoding="utf-8"))
    for key, rec in data.get("templates", {}).items():
        assert rec.get("reviewer", "").strip() and rec.get("date") and len(rec.get("template_hash", "")) == 16, key
    if data.get("names"):
        n = data["names"]
        assert n.get("reviewer", "").strip() and n.get("date") and len(n.get("pool_hash", "")) == 16


def test_self_contradiction_reported():
    import json
    from pratibimb.core.models import ModelResponse
    from pratibimb.core.scenarios import LendingScenario
    from pratibimb.core.verifier import verify
    exp = build_experiment_a(generate_lending(3, Track.A_RULES, seed=3), include_extra_ops=False)
    res = {}
    for v in exp.variants:
        gt = LendingScenario(**v.scenario).ground_truth()
        dec = "ELIGIBLE" if v.spec.rep.value == "en" else gt["decision"]       # en: decision ignores own reasons
        codes = gt["reason_codes"]
        res[(v.variant_id, 0)] = verify(v, ModelResponse(model_id="t", raw=json.dumps(
            {"decision": dec, "reason_codes": codes})))
    acc = accuracy_by_rep(exp, res)
    assert acc["hi_deva"]["self_contradiction"][0] == 0.0
    has_fail = any("FAIL" in "".join(LendingScenario(**v.scenario).ground_truth()["reason_codes"])
                   for v in exp.variants if v.spec.rep.value == "en")
    assert (acc["en"]["self_contradiction"][0] > 0) == has_fail
