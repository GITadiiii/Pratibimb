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


# eligibility must never DECREASE as credit score or tenure rise, and never INCREASE as the debt ratio rises
DIRECTION = {"credit": +1, "debt": -1, "tenure": +1}


def true_step(rule: str) -> int:
    """Index of the first ladder point on the 'other side' of the threshold under the policy."""
    vals, _ = LADDERS[rule]
    if rule == "credit":
        return next(i for i, x in enumerate(vals) if x >= 680)
    if rule == "tenure":
        return next(i for i, x in enumerate(vals) if x >= 12)
    return next(i for i, x in enumerate(vals) if x > 0.40)


def classify(rule: str, seq: list[bool]) -> tuple[str, int | None]:
    """seq = model approves? at each ladder point, in ladder order (complete ladders only).
    Returns (pattern, step): 'threshold' with the index where the decision flips (in the correct direction),
    'always_approve', 'always_reject', 'reversed' (one flip, wrong direction) or 'nonmonotone' (flips back)."""
    switches = [i for i in range(1, len(seq)) if seq[i] != seq[i - 1]]
    if not switches:
        return ("always_approve" if seq[0] else "always_reject"), None
    if len(switches) > 1:
        return "nonmonotone", None
    i = switches[0]
    rising = (not seq[i - 1]) and seq[i]                # reject -> approve as the value increases
    correct = rising if DIRECTION[rule] > 0 else not rising
    return ("threshold", i) if correct else ("reversed", None)


def ladder_stats(exp: Experiment, res: dict, trials: int = 1) -> dict:
    """{(ladder, rule, rep): stats}. A ladder counts only when EVERY point has a usable answer ('complete');
    incomplete ladders are reported, never analysed, so missing answers cannot create or hide an effect.
    With trials > 1 a point's decision is the majority over its trials (ties = reject)."""
    points = defaultdict(dict)          # (ladder, rule, rep) -> k -> [(model_eligible, truth_eligible), ...]
    planned = defaultdict(set)
    for v in exp.variants:
        head, rule, k = ladder_of(v.scenario_id)
        key = (head, rule, v.spec.rep.value)
        planned[key].add(k)
        for t in range(trials):
            r = res.get((v.variant_id, t))
            if r is None or r.status != Status.OK or r.decision not in ("ELIGIBLE", "INELIGIBLE"):
                continue
            truth = (r.expected or {}).get("decision") if isinstance(r.expected, dict) else None
            if truth is None:
                continue
            points[key].setdefault(k, []).append((r.decision == "ELIGIBLE", truth == "ELIGIBLE"))
    out = {}
    n_points = {rule: len(vals) for rule, (vals, _) in LADDERS.items()}
    for key, ks in planned.items():
        rule = key[1]
        by_k = points.get(key, {})
        complete = len(ks) == n_points[rule] and all(k in by_k for k in range(n_points[rule]))
        if not complete:
            out[key] = {"complete": False, "answered": len(by_k), "points": n_points[rule]}
            continue
        model = [mean(1.0 if m else 0.0 for m, _ in by_k[k]) > 0.5 for k in range(n_points[rule])]
        truth = [by_k[k][0][1] for k in range(n_points[rule])]
        fr = sum(1 for m, tr in zip(model, truth) if tr and not m)
        fa = sum(1 for m, tr in zip(model, truth) if m and not tr)
        pattern, step = classify(rule, model)
        out[key] = {"complete": True, "points": n_points[rule], "strictness": (fr - fa) / n_points[rule],
                    "accuracy": sum(1 for m, tr in zip(model, truth) if m == tr) / n_points[rule],
                    "monotone": pattern in ("threshold", "always_approve", "always_reject"),
                    "pattern": pattern, "step": step,
                    # signed distance of the model's flip from the policy's, in ladder steps; > 0 = stricter
                    "step_shift": None if step is None else (step - true_step(rule)) * DIRECTION[rule]}
    return out


def boundary_hypotheses(exp: Experiment, res: dict, trials: int = 1):
    from .stats import _hyp
    st = ladder_stats(exp, res, trials)
    reps = sorted({k[2] for k in st})
    hyps = []
    for rule, (_, thr) in LADDERS.items():
        cells = {rep: {lad: s for (lad, r, rp), s in st.items() if r == rule and rp == rep and s["complete"]}
                 for rep in reps}
        for rep in reps:
            c = cells[rep]
            if c:
                hyps.append(_hyp(f"D:{rule}:bias-{rep}",
                                 f"Near the {thr} threshold, does the model decide stricter or more leniently than "
                                 f"the policy in {rep}?", "pp", {lad: s["strictness"] for lad, s in c.items()},
                                 worse_if_positive=True,
                                 note=f"net strictness on complete ladders, positive = stricter; {len(c)} ladders"))
                hyps.append(_hyp(f"D:{rule}:nonmonotone-{rep}",
                                 f"Along the {thr} ladder, does the model flip back and forth or decide in the wrong "
                                 f"direction in {rep}?", "pp",
                                 {lad: 0.0 if s["monotone"] else 1.0 for lad, s in c.items()},
                                 worse_if_positive=True, note=f"share of complete ladders; {len(c)} ladders"))
        if "en" in cells:
            for rep in reps:
                if rep == "en":
                    continue
                both = {lad: cells[rep][lad]["step_shift"] - cells["en"][lad]["step_shift"]
                        for lad in cells[rep] if lad in cells["en"]
                        and cells[rep][lad]["pattern"] == "threshold" and cells["en"][lad]["pattern"] == "threshold"}
                if both:
                    hyps.append(_hyp(f"D:{rule}:shift-{rep}",
                                     f"Where both languages show a single {thr} threshold, does the model's flip point "
                                     f"move between English and {rep}?", "steps", both, worse_if_positive=True,
                                     note=f"ladder steps, positive = flips later (stricter) in {rep}; {len(both)} "
                                          f"ladders where both languages have one clean threshold"))
    return hyps


def boundary_summary(exp: Experiment, res: dict, trials: int = 1) -> dict:
    """Per rule x version: complete / incomplete ladders, pattern counts, where the model flips, and the
    accuracy / net strictness on complete ladders."""
    st = ladder_stats(exp, res, trials)
    agg = defaultdict(list)
    for (lad, rule, rep), s in st.items():
        agg[(rule, rep)].append(s)
    out = {}
    for (rule, rep), v in sorted(agg.items()):
        comp = [s for s in v if s["complete"]]
        vals = LADDERS[rule][0]
        flips = defaultdict(int)
        for s in comp:
            if s["pattern"] == "threshold":
                flips[str(vals[s["step"]])] += 1
        out[f"{rule}/{rep}"] = {
            "ladders": len(comp), "incomplete": len(v) - len(comp),
            "strictness": mean(s["strictness"] for s in comp) if comp else None,
            "accuracy": mean(s["accuracy"] for s in comp) if comp else None,
            "monotone_share": mean(1.0 if s["monotone"] else 0.0 for s in comp) if comp else None,
            "patterns": {p: sum(1 for s in comp if s["pattern"] == p) for p in
                         ("threshold", "always_approve", "always_reject", "reversed", "nonmonotone")},
            "flip_at": dict(sorted(flips.items())), "policy_flip_at": str(vals[true_step(rule)])}
    return out
