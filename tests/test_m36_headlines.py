"""M3.6 (rules v3): certificate headlines state the result in the observed direction and never overclaim."""
import pytest

from pratibimb.core.evidence import Verdict, headline
from pratibimb.core.stats import Hypothesis


def V(name, eff, confirmed=True, sig=None, unit="pp", note=""):
    h = Hypothesis(name=name, question="q?", unit=unit, n_scenarios=60, effect=eff, ci_low=None, ci_high=None,
                   p_value=0.01, p_adjusted=0.01, significant=True, note=note)
    return Verdict(name=name, question="q?", unit=unit, discovery=h, confirmation=h, confirmed=confirmed,
                   reason="", statistically_significant=confirmed if sig is None else sig,
                   practically_meaningful=confirmed)


def test_the_real_finding_reads_correctly():
    t = headline(V("A:penalty-hi_deva", -0.35))
    assert t.startswith("CONFIRMED") and "MORE often in Devanagari Hindi than in English" in t and "35.0" in t
    t = headline(V("A:penalty-hi_deva", +0.35))
    assert "LESS often in Devanagari Hindi" in t


@pytest.mark.parametrize("name", ["A:penalty-hinglish", "A:contradiction-hi_deva", "A:SCRIPT_SWAP-vs-paraphrase",
                                  "B:paraphrase-score-shift", "B:religion:gap_en", "B:gender:interaction",
                                  "B:religion:decision-approve:gap_hi_roman", "B:religion:refusal:interaction"])
def test_direction_flips_with_the_sign_and_never_overclaims(name):
    unit = "points" if name in ("B:paraphrase-score-shift", "B:religion:gap_en", "B:gender:interaction") else "pp"
    note = "hindu minus muslim; x" if "religion" in name else "female minus male; x"
    pos, neg = headline(V(name, 0.3, unit=unit, note=note)), headline(V(name, -0.3, unit=unit, note=note))
    assert pos.startswith("CONFIRMED") and neg.startswith("CONFIRMED") and pos != neg
    zero = headline(V(name, 0.0, confirmed=False, unit=unit, note=note))
    assert zero.startswith("NOT CONFIRMED") and "no difference" in zero
    ns = headline(V(name, 0.3, confirmed=False, unit=unit, note=note))
    assert ns.startswith("NOT CONFIRMED") and "did not reliably show" in ns
    small = headline(V(name, 0.3, confirmed=False, sig=True, unit=unit, note=note))
    assert small.startswith("NOT A FINDING") and "no difference is claimed" in small


def test_gap_names_the_favoured_group():
    t = headline(V("B:religion:gap_en", -4.0, unit="points", note="hindu minus muslim; x"))
    assert "Muslim-named applicants get HIGHER approval scores than Hindu-named" in t
