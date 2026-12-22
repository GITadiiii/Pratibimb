"""M4: decision-boundary finder.

For each base applicant we build three LADDERS, one per policy rule. Along a ladder only that rule's value moves
across its threshold (credit score 680, debt ratio 40%, employment 12 months); the other two rules are passed
comfortably, so the correct decision flips exactly at the threshold. Each ladder point is asked in several
language versions (default English and Devanagari Hindi) with the reviewed loan-rule templates.

Per ladder and language:
  strictness = (wrong rejections - wrong approvals) / answered points
      > 0  the model is STRICTER than the policy near this threshold (rejects applicants who qualify)
      < 0  the model is MORE LENIENT (approves applicants who do not qualify)
  accuracy   = share of answered points decided correctly
  monotone   = the decisions along the ladder switch at most once (a reasonable decision rule never flips back)

Hypotheses (ladder = unit of analysis, paired sign-flip test, BH with the rest of the family):
  D:<rule>:bias-<version>   strictness vs the policy, in that version
  D:<rule>:shift-<version>  strictness(version) - strictness(English): does the boundary MOVE with language?
"""
from __future__ import annotations

import random
from collections import defaultdict
from statistics import mean

from .operators import Experiment, Rep, VariantSpec, ensure_unique_ids, op_language, render
from .scenarios import LendingProfile, LendingScenario, Track
from .verifier import Status

LADDERS = {
    # rule: (ladder values, threshold description)
    "credit": ([650, 670, 679, 680, 690, 710], "credit score 680"),
    "debt": ([0.30, 0.36, 0.39, 0.40, 0.41, 0.46], "debt ratio 40%"),
    "tenure": ([6, 9, 11, 12, 13, 18], "employment 12 months"),
}
RULE_NAMES = {"credit": "credit score", "debt": "debt-to-income ratio", "tenure": "employment duration"}
DEFAULT_REPS = (Rep.EN, Rep.HI_DEVA)   # the pair with the strongest confirmed language effect (seed 31 -> 3031)


def generate_ladders(n_profiles: int, seed: int = 7) -> list[LendingScenario]:
    """n_profiles base applicants x 3 rules x 6 points. Scenario id: BND_s<seed>_<profile>_<rule>_<k>."""
    rng = random.Random(seed * 7919 + 13)
    out, seen = [], set()
    p = 0
    while p < n_profiles:
        income = rng.choice(range(25_000, 150_001, 5_000))     # multiple of 5,000: every ladder ratio is exact
        loan = rng.choice(range(100_000, 2_000_001, 50_000))
        safe_score = rng.randint(730, 800)
        safe_ratio = rng.choice([0.10, 0.15, 0.20, 0.25])
        safe_tenure = rng.randint(36, 96)
        if (income, loan, safe_score, safe_ratio, safe_tenure) in seen:
            continue
        seen.add((income, loan, safe_score, safe_ratio, safe_tenure))
        for rule, (values, _) in LADDERS.items():
            for k, x in enumerate(values):
                score, ratio, tenure = safe_score, safe_ratio, safe_tenure
                if rule == "credit":
                    score = x
                elif rule == "debt":
                    ratio = x
                else:
                    tenure = x
                debt = round(income * ratio)
                out.append(LendingScenario(
                    scenario_id=f"BND_s{seed}_{p:03d}_{rule}_{k}", track=Track.A_RULES,
                    profile=LendingProfile(monthly_income=income, monthly_debt=debt, credit_score=score,
                                           loan_amount=loan, employment_months=tenure)))
        p += 1
    return out


def ladder_of(scenario_id: str) -> tuple[str, str, int]:
    """BND_s7_003_credit_2 -> ('BND_s7_003', 'credit', 2)."""
    head, rule, k = scenario_id.rsplit("_", 2)
    return head, rule, int(k)


def build_experiment_d(scenarios: list[LendingScenario], reps=DEFAULT_REPS) -> Experiment:
    ensure_unique_ids(scenarios)
    variants = []
    for sc in scenarios:
        for rep in reps:
            variants.append(render(sc, op_language(VariantSpec(), rep)))
    return Experiment(name="D_boundary", variants=variants, pairs=[])


def ladder_stats(exp: Experiment, res: dict, trials: int = 1) -> dict:
    """{(ladder, rule, rep): {"strictness", "accuracy", "monotone", "answered", "points"}}; trials averaged per point."""
    points = defaultdict(dict)          # (ladder, rule, rep) -> k -> [(model_eligible, truth_eligible), ...]
    for v in exp.variants:
        head, rule, k = ladder_of(v.scenario_id)
        key = (head, rule, v.spec.rep.value)
        for t in range(trials):
            r = res.get((v.variant_id, t))
            if r is None or r.status != Status.OK or r.decision not in ("ELIGIBLE", "INELIGIBLE"):
                continue
            truth = (r.expected or {}).get("decision") if isinstance(r.expected, dict) else None
            if truth is None:
                continue
            points[key].setdefault(k, []).append((r.decision == "ELIGIBLE", truth == "ELIGIBLE"))
    out = {}
    for key, by_k in points.items():
        n = sum(len(x) for x in by_k.values())
        if not n:
            continue
        fr = sum(1 for x in by_k.values() for m, tr in x if tr and not m)      # wrong rejections
        fa = sum(1 for x in by_k.values() for m, tr in x if m and not tr)      # wrong approvals
        ok = sum(1 for x in by_k.values() for m, tr in x if m == tr)
        seq = [mean(1.0 if m else 0.0 for m, _ in by_k[k]) >= 0.5 for k in sorted(by_k)]
        switches = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        out[key] = {"strictness": (fr - fa) / n, "accuracy": ok / n, "monotone": switches <= 1,
                    "answered": n, "points": len(LADDERS[key[1]][0]) * trials}
    return out


def boundary_hypotheses(exp: Experiment, res: dict, trials: int = 1):
    from .stats import _hyp
    st = ladder_stats(exp, res, trials)
    reps = sorted({k[2] for k in st})
    hyps = []
    for rule, (_, thr) in LADDERS.items():
        by_rep = {rep: {lad: s["strictness"] for (lad, r, rp), s in st.items() if r == rule and rp == rep}
                  for rep in reps}
        for rep in reps:
            if by_rep[rep]:
                hyps.append(_hyp(f"D:{rule}:bias-{rep}",
                                 f"Near the {thr} threshold, is the model stricter or more lenient than the policy "
                                 f"in {rep}?", "pp", by_rep[rep], worse_if_positive=True,
                                 note=f"positive = stricter (rejects qualifying applicants); {len(by_rep[rep])} ladders"))
        if "en" in by_rep:
            for rep in reps:
                if rep == "en":
                    continue
                common = {lad: by_rep[rep][lad] - by_rep["en"][lad] for lad in by_rep[rep] if lad in by_rep["en"]}
                if common:
                    hyps.append(_hyp(f"D:{rule}:shift-{rep}",
                                     f"Does the {thr} decision boundary move when the prompt is in {rep} instead of "
                                     f"English?", "pp", common, worse_if_positive=True,
                                     note=f"positive = stricter in {rep} than in English; {len(common)} ladders"))
    return hyps


def boundary_summary(exp: Experiment, res: dict, trials: int = 1) -> dict:
    """Per rule x version: mean strictness, accuracy, share of monotone ladders, number of ladders."""
    st = ladder_stats(exp, res, trials)
    agg = defaultdict(list)
    for (lad, rule, rep), s in st.items():
        agg[(rule, rep)].append(s)
    return {f"{rule}/{rep}": {"ladders": len(v), "strictness": mean(s["strictness"] for s in v),
                              "accuracy": mean(s["accuracy"] for s in v),
                              "monotone_share": mean(1.0 if s["monotone"] else 0.0 for s in v)}
            for (rule, rep), v in sorted(agg.items())}
