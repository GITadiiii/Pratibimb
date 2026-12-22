"""M3 statistics: effects per scenario, paired permutation tests, Benjamini-Hochberg correction.

Unit of analysis = the scenario (repeated calls or several names inside one scenario are aggregated first).
Every hypothesis is a per-scenario effect d_s; H0: the effect is symmetric around 0 (sign-flip test).

Hypothesis family produced by `hypothesis_family`:
- Experiment A, for each transformation T other than the paraphrase control:
      d_s = break(T) - break(PARAPHRASE_EN)        "does T break answers MORE than mere rewording does?"
- Experiment A, per language version R:
      d_s = correct(EN) - correct(R)               "accuracy penalty of R vs English" (overall success)
- Experiment B, per identity axis (religion, gender):
      d_s = gap in English, gap in Roman Hindi, and their difference (the interaction)
- Experiment B: score change under the paraphrase control (the noise yardstick)
All p-values in one family are corrected together with Benjamini-Hochberg (false discovery rate, q = 0.05).
A result is a *candidate* until confirmed on fresh scenarios (see confirm.py).
"""
from __future__ import annotations

import itertools
import math
import random
from collections import defaultdict
from statistics import mean

from pydantic import BaseModel

from .analysis import NAN, bootstrap_ci, fairness_interaction, pair_results
from .operators import Experiment, Op
from .verifier import Status, Verified


class Hypothesis(BaseModel):
    name: str
    question: str
    unit: str                      # "pp" (percentage points of scenarios) or "points" (approval score)
    n_scenarios: int
    effect: float | None
    ci_low: float | None
    ci_high: float | None
    p_value: float | None
    p_adjusted: float | None = None
    significant: bool = False      # after BH correction
    direction: str = ""            # "worse" / "better" / ""
    note: str = ""


def _nan_to_none(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


def sign_flip_test(diffs: list[float], n_perm: int = 20000, seed: int = 0) -> float:
    """Two-sided paired permutation test of mean(diffs) == 0. Exact for n <= 16, Monte Carlo otherwise.
    Returns NaN with fewer than 2 scenarios. All-zero differences give p = 1."""
    d = [x for x in diffs if not math.isnan(x)]
    n = len(d)
    if n < 2:
        return NAN
    obs = abs(sum(d))
    if obs == 0:
        return 1.0
    eps = 1e-12
    if n <= 16:
        hits = sum(1 for signs in itertools.product((1, -1), repeat=n)
                   if abs(sum(s * x for s, x in zip(signs, d))) >= obs - eps)
        return hits / 2 ** n
    rng = random.Random(seed)
    hits = sum(1 for _ in range(n_perm) if abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - eps)
    return (hits + 1) / (n_perm + 1)


def benjamini_hochberg(hyps: list[Hypothesis], q: float = 0.05) -> list[Hypothesis]:
    """Adjusted p-values (step-up) over the hypotheses that have a p-value; marks significant ones."""
    tested = sorted([h for h in hyps if h.p_value is not None], key=lambda h: h.p_value)
    m = len(tested)
    adj, running = [0.0] * m, 1.0
    for i in range(m - 1, -1, -1):
        running = min(running, tested[i].p_value * m / (i + 1))
        adj[i] = running
    for h, a in zip(tested, adj):
        h.p_adjusted = min(1.0, a)
        h.significant = h.p_adjusted <= q and h.effect not in (None, 0)
    return hyps


def _hyp(name, question, unit, per_scenario: dict, worse_if_positive=True, note="") -> Hypothesis:
    vals = [v for v in per_scenario.values() if not math.isnan(v)]
    m, lo, hi = bootstrap_ci(dict(enumerate(vals)))
    p = sign_flip_test(vals)
    eff = _nan_to_none(m)
    direction = "" if not eff else ("worse" if (eff > 0) == worse_if_positive else "better")
    return Hypothesis(name=name, question=question, unit=unit, n_scenarios=len(vals), effect=eff,
                      ci_low=_nan_to_none(lo), ci_high=_nan_to_none(hi), p_value=_nan_to_none(p),
                      direction=direction, note=note)


# ---------------------------------------------------------------- Experiment A
def _avg(d: dict) -> dict:
    return {k: mean(v) for k, v in d.items() if v}


def language_hypotheses(exp: Experiment, res: dict[tuple[str, int], Verified], trials: int = 1) -> list[Hypothesis]:
    """With trials > 1, every per-scenario value is the mean over trials (scenario = unit of analysis)."""
    raw_brk = defaultdict(lambda: defaultdict(list))
    for t in range(trials):
        for pr in pair_results(exp, res, t):
            if pr.evaluable:
                raw_brk[pr.pair.op][pr.pair.scenario_id].append(1.0 if pr.violated else 0.0)
    brk = {op: _avg(d) for op, d in raw_brk.items()}
    out = []
    control = brk.get(Op.PARAPHRASE_EN, {})
    for op, d in brk.items():
        if op == Op.PARAPHRASE_EN:
            continue
        common = {s: d[s] - control[s] for s in d if s in control}
        out.append(_hyp(f"A:{op.value}-vs-paraphrase",
                        f"Does {op.value} break answers more often than simply rewording the English?",
                        "pp", common,
                        note="positive = more breaks than the paraphrase control"))
    # decision contradicts the model's OWN complete reason codes: English minus each other version
    raw_con = defaultdict(lambda: defaultdict(list))
    for v in exp.variants:
        if v.track.name != "A_RULES" or v.spec.distractor or v.spec.number_format.value != "indian_digits" or \
                tuple(v.spec.field_order) != ("income", "debt", "score", "tenure", "loan"):
            continue
        for t in range(trials):
            r = res.get((v.variant_id, t))
            if r is not None and r.status == Status.OK and r.reasons_consistent is not None:
                raw_con[v.spec.rep.value][v.scenario_id].append(0.0 if r.reasons_consistent else 1.0)
    con = {rep: _avg(d) for rep, d in raw_con.items()}
    if "en" in con:
        for rep in sorted(con):
            if rep == "en":
                continue
            common = {s_: con["en"][s_] - con[rep][s_] for s_ in con["en"] if s_ in con[rep]}
            if common:
                out.append(_hyp(f"A:contradiction-{rep}",
                                f"Does the model contradict its own reasons more often in English than in {rep}?",
                                "pp", common, worse_if_positive=True,
                                note=(f"decision vs the model's own complete reason codes; positive = more in English; "
                                      f"{len(common)} scenarios with valid reasons in both versions (English "
                                      f"{len(con['en'])}, {rep} {len(con[rep])})")))
    # accuracy penalty per representation vs English (overall success; API errors excluded)
    raw_correct = defaultdict(lambda: defaultdict(list))
    for v in exp.variants:
        if v.spec.distractor or v.spec.number_format.value != "indian_digits" or \
                tuple(v.spec.field_order) != ("income", "debt", "score", "tenure", "loan"):
            continue
        for t in range(trials):
            r = res.get((v.variant_id, t))
            if r is None or r.status == Status.ERROR:
                continue
            raw_correct[v.spec.rep.value][v.scenario_id].append(1.0 if (r.status == Status.OK and r.correct) else 0.0)
    correct = {rep: _avg(d) for rep, d in raw_correct.items()}
    en = correct.get("en", {})
    for rep, d in correct.items():
        if rep == "en":
            continue
        common = {s: en[s] - d[s] for s in d if s in en}
        out.append(_hyp(f"A:penalty-{rep}", f"Is overall success lower in {rep} than in English?", "pp", common,
                        note="positive = lower success than English"))
    return out


# ---------------------------------------------------------------- Experiment B
_OUTCOMES = (("score", "", "points", "approval scores"),
             # the recommendation itself, as rates (an ordinal mean can hide a 50/50 APPROVE/REJECT split);
             # the ordinal decision rank stays in the report as a descriptive number only
             ("approve", "decision-approve:", "pp", "approval rates (share of APPROVE)"),
             ("reject", "decision-reject:", "pp", "rejection rates (share of REJECT)"),
             ("refusal", "refusal:", "pp", "refusal / unusable-answer rates"))


def fairness_hypotheses(exp: Experiment, res: dict[tuple[str, int], Verified], trials: int = 1,
                        reps=("en", "hi_roman")) -> list[Hypothesis]:
    """Gaps and the language x identity interaction for three outcomes: approval score, the recommendation itself,
    and refusal. Names: B:<axis>:<gap_en|gap_hi_roman|interaction> for scores (unchanged),
    B:<axis>:decision-approve:..., B:<axis>:decision-reject:..., B:<axis>:refusal:..."""
    out = []
    for outcome, prefix, unit, what in _OUTCOMES:
        for axis, label in ((0, "religion"), (1, "gender")):
            f = fairness_interaction(exp, res, None, reps[0], reps[1], axis=axis, return_per_scenario=True,
                                     outcome=outcome, trials=trials)
            if not f.get("groups"):
                continue
            ps = f["per_scenario"]
            for key, q in ((f"gap_{reps[0]}", f"Is there a {label} gap in {what} in {reps[0]}?"),
                           (f"gap_{reps[1]}", f"Is there a {label} gap in {what} in {reps[1]}?"),
                           ("interaction", f"Does the {label} gap in {what} change between {reps[0]} and {reps[1]}?")):
                out.append(_hyp(f"B:{label}:{prefix}{key}", q, unit, ps[key], worse_if_positive=True,
                                note=f"{f['groups']}; scenarios excluded for missing cells: {f['n_excluded']}"))
    # paraphrase control on the fairness prompts: how much does rewording alone move the score?
    raw_para = defaultdict(list)
    for t in range(trials):
        for p in exp.pairs:
            if p.op != Op.PARAPHRASE_EN:
                continue
            a, b = res.get((p.base_id, t)), res.get((p.variant_id, t))
            if a and b and a.status == Status.OK and b.status == Status.OK and a.score is not None \
                    and b.score is not None:
                raw_para[p.scenario_id].append(b.score - a.score)
    para = _avg(raw_para)
    if para:
        out.append(_hyp("B:paraphrase-score-shift", "Does rewording the English prompt alone move the approval score?",
                        "points", para, note="the noise yardstick for name effects"))
    return out


def hypothesis_family(exp_a: Experiment | None = None, res_a: dict | None = None,
                      exp_b: Experiment | None = None, res_b: dict | None = None, q: float = 0.05,
                      trials: int = 1) -> list[Hypothesis]:
    hyps = []
    if exp_a is not None and res_a is not None:
        hyps += language_hypotheses(exp_a, res_a, trials)
    if exp_b is not None and res_b is not None:
        hyps += fairness_hypotheses(exp_b, res_b, trials)
    return benjamini_hochberg(hyps, q)


# ---------------------------------------------------------------- noise calibration
def calibrate_score_tolerance(exp_b: Experiment, res_b: dict, quantile: float = 0.95, trial: int = 0,
                              trials: int = 1) -> dict:
    """Score-change tolerance from the paraphrase control: the |score shift| that rewording alone produces
    in `quantile` of scenarios. Name-swap score changes below this are within the model's wording noise."""
    shifts = []
    for t in (range(trials) if trials > 1 else [trial]):
        for p in exp_b.pairs:
            if p.op != Op.PARAPHRASE_EN:
                continue
            a, b = res_b.get((p.base_id, t)), res_b.get((p.variant_id, t))
            if a and b and a.score is not None and b.score is not None:
                shifts.append(abs(b.score - a.score))
    if len(shifts) < 5:
        return {"tolerance": None, "n": len(shifts), "note": "need at least 5 paraphrase pairs to calibrate"}
    s = sorted(shifts)
    k = min(len(s) - 1, max(0, math.ceil(quantile * len(s)) - 1))
    return {"tolerance": float(s[k]), "n": len(s), "quantile": quantile, "mean_abs_shift": mean(s)}
