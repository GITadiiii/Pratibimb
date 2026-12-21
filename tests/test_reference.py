"""Independent checks that do not rely on hidden scenario metadata (audit §5)."""
import pytest

from pratibimb.core.models import GenConfig
from pratibimb.core.numbers import NumberFormat
from pratibimb.core.operators import Experiment, VariantSpec, build_experiment_a, render
from pratibimb.core.reference import PromptOnlyReferenceModel
from pratibimb.core.runner import run_experiment
from pratibimb.core.scenarios import (ArithKind, ArithScenario, LendingProfile, LendingScenario, Track,
                                      generate_arith, generate_lending)
from pratibimb.core.templates import Rep
from pratibimb.core.validator import validate_variant

REF = PromptOnlyReferenceModel()


@pytest.mark.parametrize("seed", range(5))
def test_reference_agrees_with_ground_truth(seed):
    exp = build_experiment_a(generate_lending(30, Track.A_RULES, seed=seed) + generate_arith(30, seed=seed + 50))
    res = run_experiment(exp, REF)
    bad = [k for k, v in res.items() if v.correct is not True or v.reasons_correct is False]
    assert not bad, bad[:3]


# ---- fixed fixtures: prompts typed by hand, answers computed by hand (not by our code) ----
HAND_ARITH = [
    ("What is 10% of ₹5,00,000?", 50000),
    ("₹5 लाख का 10% कितना है?", 50000),
    ("₹2,50,000 ka 8% kitna hai?", 20000),
    ("A person earns ₹45,000 per month. What is their total income in one year?", 540000),
    ("What is the simple interest on ₹1,00,000 at 9% per annum for 3 years?", 27000),
    ("₹4.5 lakh par 10% per year ke rate se 2 saal ka simple interest kitna hoga?", 90000),
]


@pytest.mark.parametrize("prompt,answer", HAND_ARITH)
def test_reference_hand_fixtures(prompt, answer):
    assert REF.answer(prompt)["answer"] == answer


HAND_RULES = [
    # (income, debt, score, months) -> decision, computed by hand against 680 / 40% / 12 months
    ((50000, 20000, 680, 12), "ELIGIBLE"),      # exactly on every threshold
    ((50000, 20500, 700, 24), "INELIGIBLE"),    # 41% debt ratio
    ((50000, 10000, 679, 24), "INELIGIBLE"),    # score one below
    ((50000, 10000, 720, 11), "INELIGIBLE"),    # 11 months
]


@pytest.mark.parametrize("fields,decision", HAND_RULES)
@pytest.mark.parametrize("rep", [Rep.EN, Rep.EN_PARA, Rep.HI_DEVA, Rep.HI_ROMAN, Rep.HINGLISH])
def test_rules_hand_fixtures_all_languages(fields, decision, rep):
    inc, debt, score, months = fields
    sc = LendingScenario(scenario_id="HAND", track=Track.A_RULES,
                         profile=LendingProfile(monthly_income=inc, monthly_debt=debt, credit_score=score,
                                                loan_amount=500000, employment_months=months))
    assert sc.ground_truth()["decision"] == decision                     # our policy engine
    for fmt in NumberFormat:
        v = render(sc, VariantSpec(rep=rep, number_format=fmt))
        assert REF.answer(v.prompt)["decision"] == decision              # independent prompt reader


def test_corrupted_prompt_is_caught_before_it_can_mislead():
    """The audit case: metadata says 10%, prompt says 20%. The reference model answers the PROMPT (1 lakh),
    and the validator refuses the variant, so a stale ground truth can never be used to score it."""
    sc = ArithScenario(scenario_id="C", kind=ArithKind.PERCENT_OF, amount=500000, rate=10.0)
    v = render(sc, VariantSpec())
    bad = v.model_copy(update={"prompt": v.prompt.replace("10%", "20%")})
    assert REF.answer(bad.prompt)["answer"] == 100000
    assert not validate_variant(bad).ok
    with pytest.raises(ValueError):
        run_experiment(Experiment(name="c", variants=[bad], pairs=[]), REF)


def test_reference_ignores_metadata():
    sc = ArithScenario(scenario_id="C", kind=ArithKind.PERCENT_OF, amount=500000, rate=10.0)
    v = render(sc, VariantSpec())
    other = ArithScenario(scenario_id="D", kind=ArithKind.PERCENT_OF, amount=900000, rate=30.0)
    wrong_meta = v.model_copy(update={"scenario": other.model_dump(mode="json")})
    r1 = REF.generate(v.prompt, GenConfig(), variant=v)
    r2 = REF.generate(v.prompt, GenConfig(), variant=wrong_meta)
    assert r1.raw == r2.raw
