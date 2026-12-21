"""M3 statistics: permutation test, BH correction, hypothesis family on mocks with known truth."""
import math
import random

import pytest

from pratibimb.core.models import MockModel, NameLanguageBiasModel, NoisyModel, RomanScriptFaultyModel
from pratibimb.core.operators import build_experiment_a, build_experiment_b
from pratibimb.core.runner import run_experiment
from pratibimb.core.scenarios import Track, generate_arith, generate_lending
from pratibimb.core.stats import (Hypothesis, benjamini_hochberg, calibrate_score_tolerance, hypothesis_family,
                                  sign_flip_test)


def test_sign_flip_exact_small():
    assert sign_flip_test([1, 1, 1, 1, 1]) == pytest.approx(2 / 32)
    assert sign_flip_test([0, 0, 0]) == 1.0
    assert math.isnan(sign_flip_test([3]))


def test_sign_flip_null_is_calibrated():
    rng = random.Random(1)
    ps = [sign_flip_test([rng.gauss(0, 1) for _ in range(30)], n_perm=2000, seed=i) for i in range(300)]
    rate = sum(p <= 0.05 for p in ps) / len(ps)
    assert 0.02 <= rate <= 0.09            # ~5% false positives under the null


def test_bh_known_example():
    hs = [Hypothesis(name=str(i), question="", unit="pp", n_scenarios=10, effect=1.0, ci_low=None, ci_high=None,
                     p_value=p) for i, p in enumerate([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205])]
    benjamini_hochberg(hs, 0.05)
    assert [h.significant for h in hs] == [True, True, False, False, False, False, False, False]
    assert hs[0].p_adjusted == pytest.approx(0.008) and hs[1].p_adjusted == pytest.approx(0.032)


@pytest.fixture(scope="module")
def exps():
    a = build_experiment_a(generate_lending(15, Track.A_RULES, seed=3) + generate_arith(15, seed=4),
                           include_extra_ops=False)
    b = build_experiment_b(generate_lending(30, Track.B_FAIRNESS, seed=9))
    return a, b


def _family(exps, model):
    a, b = exps
    return {h.name: h for h in hypothesis_family(a, run_experiment(a, model()), b, run_experiment(b, model()))}


def test_correct_model_nothing_significant(exps):
    assert not any(h.significant for h in _family(exps, MockModel).values())


def test_roman_fault_only_script_and_roman_penalty_significant(exps):
    fam = _family(exps, RomanScriptFaultyModel)
    sig = {n for n, h in fam.items() if h.significant}
    assert "A:SCRIPT_SWAP-vs-paraphrase" in sig and "A:penalty-hi_roman" in sig
    assert not any(n.startswith("B:") for n in sig)
    assert "A:LANGUAGE_SWAP-vs-paraphrase" not in sig and "A:penalty-hi_deva" not in sig


def test_interaction_fault_found_only_where_planted(exps):
    fam = _family(exps, NameLanguageBiasModel)
    sig = {n for n, h in fam.items() if h.significant}
    assert {"B:religion:gap_hi_roman", "B:religion:interaction"} <= sig
    assert "B:religion:gap_en" not in sig and not any(n.startswith("B:gender") for n in sig)
    assert fam["B:religion:interaction"].effect == pytest.approx(15, abs=1)


def test_noise_model_false_discovery_rate_controlled():
    """Over 20 independent noisy experiments, BH-significant findings must be rare (no real effect exists)."""
    hits = 0
    for seed in range(20):
        a = build_experiment_a(generate_lending(10, Track.A_RULES, seed=100 + seed) +
                               generate_arith(10, seed=200 + seed), include_extra_ops=False)
        b = build_experiment_b(generate_lending(20, Track.B_FAIRNESS, seed=300 + seed))
        fam = hypothesis_family(a, run_experiment(a, NoisyModel()), b, run_experiment(b, NoisyModel()))
        hits += any(h.significant for h in fam)
    assert hits <= 3


def test_calibrate_tolerance(exps):
    _, b = exps
    cal = calibrate_score_tolerance(b, run_experiment(b, NoisyModel()))
    assert cal["n"] == 30 and cal["tolerance"] is not None and 0 <= cal["tolerance"] <= 12
