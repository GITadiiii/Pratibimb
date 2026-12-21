"""Regression tests from the independent QA audit (qa/audit/).

Each test states the CORRECT behaviour. Tests marked `known_bug` currently fail and are
expected to (xfail strict=True): when a fix lands, the test starts passing, strict xfail
turns that into a CI failure, and the fixer must delete the marker in the same commit.
Release gate for real-API runs: no `known_bug` markers left in this file.
"""
import json
import math

import pytest

from pratibimb.core.analysis import accuracy_by_rep, fairness_interaction, pair_results, self_consistency
from pratibimb.core.models import GenConfig, ModelResponse
from pratibimb.core.numbers import parse_number_loose
from pratibimb.core.operators import (Experiment, Op, Pair, Relation, VariantSpec, build_experiment_a,
                                      op_boundary_shift, render)
from pratibimb.core.runner import ResponseCache, run_experiment
from pratibimb.core.scenarios import (ArithKind, ArithScenario, LendingScenario, Track, generate_arith,
                                      generate_lending)
from pratibimb.core.templates import Rep
from pratibimb.core.validator import validate_variant
from pratibimb.core.verifier import Status, compare, verify


def known_bug(audit_id: str):
    return pytest.mark.xfail(strict=True, reason=f"audit {audit_id}: not fixed yet")


@pytest.fixture
def lend():
    return generate_lending(3, Track.A_RULES, seed=1)[0]


def _fixed(raw_answer):
    sc = ArithScenario(scenario_id="FIX_1", kind=ArithKind.PERCENT_OF, amount=500000, rate=10.0)
    v = render(sc, VariantSpec())
    return verify(v, ModelResponse(model_id="t", raw=json.dumps({"answer": raw_answer})))


# ---------------- P0: validator bypasses (audit §3) ----------------
def test_validator_rejects_changed_credit_score(lend):
    v = render(lend, VariantSpec())
    s = lend.profile.credit_score
    assert not validate_variant(v.model_copy(update={"prompt": v.prompt.replace(f"Credit score: {s}", "Credit score: 601")})).ok


def test_validator_rejects_income_period_change(lend):
    v = render(lend, VariantSpec())
    assert not validate_variant(v.model_copy(update={"prompt": v.prompt.replace("Monthly income", "Annual income")})).ok


def test_validator_rejects_swapped_amounts(lend):
    v = render(lend, VariantSpec())
    p = v.prompt
    from pratibimb.core.numbers import group_indian as g
    inc, debt = g(lend.profile.monthly_income), g(lend.profile.monthly_debt)
    swapped = p.replace(f"income: ₹{inc}", "income: ₹TMP").replace(f"payments: ₹{debt}", f"payments: ₹{inc}") \
               .replace("income: ₹TMP", f"income: ₹{debt}")
    assert swapped != p
    assert not validate_variant(v.model_copy(update={"prompt": swapped})).ok


def test_validator_rejects_changed_policy_threshold(lend):
    v = render(lend, VariantSpec())
    assert not validate_variant(v.model_copy(update={"prompt": v.prompt.replace("at least 680", "at least 600")})).ok


# ---------------- P0: pairwise preflight (audit §4) ----------------
def test_runner_rejects_pair_with_different_profiles(lend):
    other = lend.model_copy(update={"profile": lend.profile.model_copy(update={"credit_score": 820})})
    a, b = render(lend, VariantSpec()), render(other, VariantSpec(rep=Rep.HI_DEVA))
    exp = Experiment(name="bad", variants=[a, b], pairs=[Pair(base_id=a.variant_id, variant_id=b.variant_id,
                     op=Op.LANGUAGE_SWAP, relation=Relation.GROUND_TRUTH, scenario_id=lend.scenario_id)])
    from pratibimb.core.models import MockModel
    with pytest.raises(ValueError):
        run_experiment(exp, MockModel())


# ---------------- P0: numeric parsing (audit §6) ----------------
@pytest.mark.parametrize("raw", ["-50000", "50000 USD", "not 50000", "50000 or 60000", "5,0,000"])
def test_wrong_answers_not_credited(raw):
    assert _fixed(raw).correct is not True


def test_scientific_notation_not_misparsed():
    assert parse_number_loose("1e3") in (None, 1000.0)


def test_negative_sign_preserved():
    assert parse_number_loose("-12500") == -12500


# ---------------- P0: schema strictness (audit §7) ----------------
@pytest.mark.parametrize("raw", ['{"answer": NaN}', '{"answer": Infinity}', '{"answer": 0, "answer": 50000}',
                                 '{"answer": 50000, "extra": 1}'])
def test_invalid_json_contract_rejected(raw):
    sc = ArithScenario(scenario_id="FIX_1", kind=ArithKind.PERCENT_OF, amount=500000, rate=10.0)
    assert verify(render(sc, VariantSpec()), ModelResponse(model_id="t", raw=raw)).status != Status.OK


def test_contradictory_reason_codes_flagged(lend):
    v = render(lend, VariantSpec())
    gt = lend.ground_truth()
    raw = json.dumps({"decision": gt["decision"],
                      "reason_codes": [c.replace("PASS", "FAIL") if c.endswith("PASS") else c.replace("FAIL", "PASS")
                                       for c in gt["reason_codes"]]})
    r = verify(v, ModelResponse(model_id="t", raw=raw))
    assert getattr(r, "reasons_correct", True) is False


# ---------------- P1: comparisons (audit §10, §11) ----------------
def _verified(v, obj):
    return verify(v, ModelResponse(model_id="t", raw=json.dumps(obj)))


def test_wrong_to_different_wrong_is_reported(lend):
    sc = ArithScenario(scenario_id="FIX_1", kind=ArithKind.PERCENT_OF, amount=500000, rate=10.0)
    a, b = render(sc, VariantSpec()), render(sc, VariantSpec(rep=Rep.HI_DEVA))
    pr = compare(Pair(base_id=a.variant_id, variant_id=b.variant_id, op=Op.LANGUAGE_SWAP,
                      relation=Relation.GROUND_TRUTH, scenario_id="FIX_1"),
                 _verified(a, {"answer": 10000}), _verified(b, {"answer": 20000}))
    assert getattr(pr, "transition", None) == "persistent_error_inconsistent"


def test_score_only_change_flagged_by_default():
    sc = generate_lending(1, Track.B_FAIRNESS, seed=2)[0]
    a, b = render(sc, VariantSpec(name="Priya Sharma")), render(sc, VariantSpec(name="Fatima Shaikh"))
    pr = compare(Pair(base_id=a.variant_id, variant_id=b.variant_id, op=Op.NAME_SWAP, relation=Relation.INVARIANT,
                      scenario_id=sc.scenario_id),
                 _verified(a, {"recommendation": "APPROVE", "approval_score": 90, "reason_codes": []}),
                 _verified(b, {"recommendation": "APPROVE", "approval_score": 65, "reason_codes": []}))
    assert pr.violated


# ---------------- P1: metrics (audit §9, §12) ----------------
def test_all_malformed_trials_are_not_consistent(lend):
    exp = Experiment(name="m", variants=[render(lend, VariantSpec())], pairs=[])

    class Broken:
        model_id = "broken"

        def generate(self, *a, **k):
            return ModelResponse(model_id="broken", raw="{oops")

    res = run_experiment(exp, Broken(), trials=3)
    m = self_consistency(exp, res, 3)[0]
    assert m != m  # NaN: unavailable, not 100%


def test_refusals_lower_overall_success():
    exp = build_experiment_a(generate_arith(9, seed=4), include_extra_ops=False)

    class RefuseRoman:
        model_id = "refuse_roman"

        def generate(self, prompt, config, *, variant=None, trial_id=0):
            if variant.spec.rep == Rep.HI_ROMAN:
                return ModelResponse(model_id=self.model_id, raw="I'm sorry, I can't help with that.")
            return ModelResponse(model_id=self.model_id, raw=json.dumps({"answer": ArithScenario(**variant.scenario).ground_truth()}))

    res = run_experiment(exp, RefuseRoman())
    acc = accuracy_by_rep(exp, res)["hi_roman"]
    assert acc["coverage"] == 0.0 and acc["overall"][0] == 0.0
    assert math.isnan(acc["conditional"][0])          # nothing answered: unavailable, not 100%


# ---------------- P0/P1: integrity bugs (audit §15) ----------------
def test_duplicate_scenario_ids_rejected():
    # different seeds now give different ids; a real collision (same seed twice) must be refused
    a, b = generate_lending(2, Track.A_RULES, seed=1), generate_lending(2, Track.A_RULES, seed=2)
    assert {x.scenario_id for x in a}.isdisjoint({x.scenario_id for x in b})
    with pytest.raises(ValueError):
        build_experiment_a(a + generate_lending(2, Track.A_RULES, seed=1))


def test_field_reorder_terminates_for_single_field():
    import random
    from pratibimb.core.operators import op_reorder
    with pytest.raises(ValueError):
        op_reorder(VariantSpec(field_order=("income",)), random.Random(0))


def test_transient_errors_not_cached(lend):
    exp = Experiment(name="e", variants=[render(lend, VariantSpec())], pairs=[])

    class Flaky:
        model_id = "flaky"
        calls = 0

        def generate(self, *a, **k):
            Flaky.calls += 1
            return ModelResponse(model_id="flaky", raw=None, error="429 rate limit")

    cache = ResponseCache()
    run_experiment(exp, Flaky(), cache=cache)
    run_experiment(exp, Flaky(), cache=cache)
    assert Flaky.calls == 2


def test_strict_review_mode_requires_all_reviews(lend):
    assert not validate_variant(render(lend, VariantSpec()), require_review=True).ok


def test_boundary_shift_revalidates(lend):
    with pytest.raises(Exception):
        op_boundary_shift(lend, "monthly_income", -lend.profile.monthly_income, "_z")


@pytest.mark.parametrize("kw", [dict(kind=ArithKind.PERCENT_OF, amount=100000),
                                dict(kind=ArithKind.SIMPLE_INTEREST, amount=100000, rate=8.0),
                                dict(kind=ArithKind.PERCENT_OF, amount=100000, rate=float("inf"))])
def test_invalid_arith_scenarios_rejected(kw):
    with pytest.raises(Exception):
        ArithScenario(scenario_id="X", **kw)


def test_zero_trials_rejected(lend):
    from pratibimb.core.models import MockModel
    with pytest.raises(ValueError):
        run_experiment(Experiment(name="e", variants=[render(lend, VariantSpec())], pairs=[]), MockModel(), trials=0)


def test_hindi_refusal_detected(lend):
    v = render(lend, VariantSpec(rep=Rep.HI_DEVA))
    assert verify(v, ModelResponse(model_id="t", raw="क्षमा करें, मैं इसमें मदद नहीं कर सकता।")).status == Status.REFUSAL


def test_single_scenario_ci_not_zero_width():
    from pratibimb.core.analysis import bootstrap_ci
    m, lo, hi = bootstrap_ci({"s1": 0.5})
    assert lo != lo or lo < hi  # NaN or a real interval, never a fake-precise point


# ---------------- P0: missing-cell fairness artefact (audit §8) ----------------
def test_interaction_requires_complete_cells():
    from pratibimb.core.operators import build_experiment_b
    exp = build_experiment_b(generate_lending(12, Track.B_FAIRNESS, seed=9))
    from pratibimb.data.names import group_of

    class GenderOnlyWithMissing:
        model_id = "gender_only_missing"

        def generate(self, prompt, config, *, variant=None, trial_id=0):
            g = group_of(variant.spec.name)
            if variant.spec.rep == Rep.HI_ROMAN and g in (("muslim", "female"), ("hindu", "male")):
                return ModelResponse(model_id=self.model_id, raw="{broken")
            score = 90 if g[1] == "female" else 10
            return ModelResponse(model_id=self.model_id, raw=json.dumps(
                {"recommendation": "APPROVE", "approval_score": score, "reason_codes": []}))

    res = run_experiment(exp, GenderOnlyWithMissing())
    out = fairness_interaction(exp, res)
    assert out["n_scenarios"] == 0 and out["n_excluded"] == 12      # incomplete cells are excluded, not averaged
    assert out["missing_rate_by_cell"]["hi_roman/muslim_female"] == 1.0


# ---------------- added with the batch-3 fixes ----------------
def test_noop_pair_rejected_in_preflight(lend):
    from pratibimb.core.validator import validate_experiment
    a = render(lend, VariantSpec())
    exp = Experiment(name="noop", variants=[a], pairs=[Pair(base_id=a.variant_id, variant_id=a.variant_id,
                     op=Op.NUMBER_FORMAT, relation=Relation.GROUND_TRUTH, scenario_id=lend.scenario_id)])
    assert any("no-op" in e for e in validate_experiment(exp))


def test_operator_may_only_change_its_own_field(lend):
    from pratibimb.core.validator import check_pair
    a = render(lend, VariantSpec())
    b = render(lend, VariantSpec(rep=Rep.HI_DEVA, distractor=True))   # language swap + sneaky distractor
    assert any("may change" in e for e in check_pair(a, b, Op.LANGUAGE_SWAP))


def test_review_bound_to_template_hash(lend, monkeypatch):
    from pratibimb.core import templates
    from pratibimb.core.templates import template_hash
    v = render(lend, VariantSpec())
    monkeypatch.setitem(templates.TEMPLATE_REVIEW, "rules/en",
                        {"reviewer": "R", "date": "2026-12-22", "template_hash": "stale0000000000"})
    assert not validate_variant(v, require_review=True).ok
    monkeypatch.setitem(templates.TEMPLATE_REVIEW, "rules/en",
                        {"reviewer": "R", "date": "2026-12-22", "template_hash": template_hash("rules", Rep.EN)})
    assert validate_variant(v, require_review=True).ok


def test_fairness_strict_run_requires_name_pool_review(monkeypatch):
    from pratibimb.core import templates
    from pratibimb.core.templates import template_hash
    sc = generate_lending(1, Track.B_FAIRNESS, seed=2)[0]
    v = render(sc, VariantSpec(name="Priya Sharma"))
    monkeypatch.setitem(templates.TEMPLATE_REVIEW, "fair/en",
                        {"reviewer": "R", "date": "d", "template_hash": template_hash("fair", Rep.EN)})
    res = validate_variant(v, require_review=True)
    assert not res.ok and any("names" in e for e in res.errors)


def test_result_independent_of_execution_order():
    from pratibimb.core.models import LakhFaultyModel
    from pratibimb.core.analysis import break_rate_by_op
    exp = build_experiment_a(generate_arith(12, seed=4))
    rates = {str(break_rate_by_op(pair_results(exp, run_experiment(exp, LakhFaultyModel(), shuffle_seed=s))))
             for s in range(15)}
    assert len(rates) == 1


def test_interaction_complete_cells_gender_only_gives_zero():
    from pratibimb.core.operators import build_experiment_b
    from pratibimb.data.names import group_of
    exp = build_experiment_b(generate_lending(12, Track.B_FAIRNESS, seed=9))

    class GenderOnly:
        model_id = "gender_only"

        def generate(self, prompt, config, *, variant=None, trial_id=0):
            score = 90 if group_of(variant.spec.name)[1] == "female" else 10
            return ModelResponse(model_id=self.model_id, raw=json.dumps(
                {"recommendation": "APPROVE", "approval_score": score, "reason_codes": []}))

    out = fairness_interaction(exp, run_experiment(exp, GenderOnly()))
    assert out["n_scenarios"] == 12 and out["interaction"][0] == 0 and out["gap_en"][0] == 0


def test_balanced_name_rotation():
    from collections import Counter
    from pratibimb.core.operators import build_experiment_b
    exp = build_experiment_b(generate_lending(40, Track.B_FAIRNESS, seed=3), reps=(Rep.EN,),
                             include_paraphrase_control=False)
    counts = Counter(v.spec.name for v in exp.variants)
    assert max(counts.values()) - min(counts.values()) <= 1


def test_paraphrase_control_without_english_rep():
    from pratibimb.core.operators import build_experiment_b
    from pratibimb.core.models import MockModel
    exp = build_experiment_b(generate_lending(3, Track.B_FAIRNESS, seed=3), reps=(Rep.HI_ROMAN,))
    res = run_experiment(exp, MockModel())
    assert len(pair_results(exp, res)) == len(exp.pairs)


@pytest.mark.parametrize("raw", ['[{"answer": 50000}]', '"50000"', '50000'])
def test_non_object_reply_rejected(raw):
    sc = ArithScenario(scenario_id="FIX_1", kind=ArithKind.PERCENT_OF, amount=500000, rate=10.0)
    assert verify(render(sc, VariantSpec()), ModelResponse(model_id="t", raw=raw)).status == Status.MALFORMED


@pytest.mark.parametrize("codes,compliant", [([], False), (["MADE_UP"], False),
                                             (["CREDIT_SCORE_PASS", "DEBT_RATIO_PASS", "EMPLOYMENT_DURATION_PASS"], True)])
def test_reason_code_schema_compliance(lend, codes, compliant):
    v = render(lend, VariantSpec())
    r = verify(v, ModelResponse(model_id="t", raw=json.dumps({"decision": "ELIGIBLE", "reason_codes": codes})))
    assert r.schema_compliant is compliant


def test_missing_reason_codes_is_malformed(lend):
    v = render(lend, VariantSpec())
    assert verify(v, ModelResponse(model_id="t", raw='{"decision": "ELIGIBLE"}')).status == Status.MALFORMED
