"""M5: Mitigation Lab.

Does a proposed fix actually reduce the failures Pratibimb found, without creating new ones?

Design (experiment m-<mitigation>): the decision-boundary ladders of M4 (3 rules x 6 points per applicant), each
point asked TWICE in every language: once with the baseline prompt and once with the reviewed mitigation text
added. Baseline and mitigated answers come from the same model, the same applicants and the same run, so the only
difference is the mitigation.

Per applicant ladder, rule and language: accuracy = share of the 6 points decided correctly (complete ladders only,
in BOTH conditions; incomplete ladders are reported, never analysed).

Hypotheses (unit = applicant ladder, paired sign-flip test, BH over the family, confirmed on fresh applicants):
  M:<mit>:<rule>:lift-<rep>  accuracy(mitigated) - accuracy(baseline). Positive = the fix helps; a confirmed
                             NEGATIVE lift is a regression (the fix makes that rule worse in that language).
  M:<mit>:<rule>:gap-<rep>   |acc(rep) - acc(en)| mitigated minus the same gap at baseline (rep != en).
                             Negative = the fix narrows the language gap.
Cost (reported, not tested): prompt length, reply length and answer latency per condition.
"""
from __future__ import annotations

from collections import defaultdict
from statistics import mean

from .boundary import DEFAULT_REPS, LADDERS, ladder_stats
from .operators import Experiment, VariantSpec, ensure_unique_ids, op_language, render
from .templates import MITIGATION_NAMES

LABEL = {"checklist": "rule-by-rule checklist", "ratio": "precomputed debt-to-income ratio"}


def build_experiment_m(scenarios, mitigation: str, reps=DEFAULT_REPS) -> Experiment:
    if mitigation not in MITIGATION_NAMES:
        raise ValueError(f"unknown mitigation {mitigation!r}; choose from {MITIGATION_NAMES}")
    ensure_unique_ids(scenarios)
    variants = []
    for sc in scenarios:
        for rep in reps:
            base = op_language(VariantSpec(), rep)
            variants.append(render(sc, base))
            variants.append(render(sc, base.model_copy(update={"mitigation": mitigation})))
    return Experiment(name=f"M_mitigation-{mitigation}", variants=variants, pairs=[])


def split(exp: Experiment) -> tuple[Experiment, Experiment, str]:
    base = [v for v in exp.variants if v.spec.mitigation is None]
    mit = [v for v in exp.variants if v.spec.mitigation is not None]
    names = {v.spec.mitigation for v in mit}
    if len(names) != 1:
        raise ValueError("a mitigation experiment must contain exactly one mitigation")
    return (Experiment(name=exp.name + "/baseline", variants=base, pairs=[]),
            Experiment(name=exp.name + "/mitigated", variants=mit, pairs=[]), names.pop())


def _paired(exp: Experiment, res: dict, trials: int):
    b, m, mit = split(exp)
    sb, sm = ladder_stats(b, res, trials), ladder_stats(m, res, trials)
    both = {k for k in sb if k in sm and sb[k]["complete"] and sm[k]["complete"]}
    return mit, sb, sm, both


def mitigation_hypotheses(exp: Experiment, res: dict, trials: int = 1):
    from .stats import _hyp
    mit, sb, sm, both = _paired(exp, res, trials)
    reps = sorted({k[2] for k in sb})
    hyps = []
    for rule, (_, thr) in LADDERS.items():
        for rep in reps:
            keys = sorted(k for k in both if k[1] == rule and k[2] == rep)
            if keys:
                hyps.append(_hyp(f"M:{mit}:{rule}:lift-{rep}",
                                 f"Near the {thr} threshold in {rep}, does adding the {LABEL[mit]} change how often "
                                 f"the model decides correctly?", "pp",
                                 {k[0]: sm[k]["accuracy"] - sb[k]["accuracy"] for k in keys},
                                 worse_if_positive=False,
                                 note=f"accuracy with minus without the mitigation, same applicants; {len(keys)} "
                                      f"ladders complete in both conditions"))
        for rep in reps:
            if rep == "en":
                continue
            heads = sorted({k[0] for k in both if k[1] == rule and k[2] == rep}
                           & {k[0] for k in both if k[1] == rule and k[2] == "en"})
            if heads:
                d = {h: abs(sm[(h, rule, rep)]["accuracy"] - sm[(h, rule, "en")]["accuracy"])
                     - abs(sb[(h, rule, rep)]["accuracy"] - sb[(h, rule, "en")]["accuracy"]) for h in heads}
                hyps.append(_hyp(f"M:{mit}:{rule}:gap-{rep}",
                                 f"Near the {thr} threshold, does the {LABEL[mit]} change the accuracy gap between "
                                 f"{rep} and English?", "pp", d, worse_if_positive=True,
                                 note=f"gap with minus gap without the mitigation, negative = narrower; {len(heads)} "
                                      f"applicants complete in all four cells"))
    return hyps


def mitigation_summary(exp: Experiment, res: dict, trials: int = 1, latency: dict | None = None) -> dict:
    """Per rule x language: baseline vs mitigated accuracy on ladders complete in both conditions, plus how many
    ladders got better / worse, and the cost of the mitigation (prompt and reply length, latency)."""
    mit, sb, sm, both = _paired(exp, res, trials)
    out = {"mitigation": mit, "label": LABEL[mit], "rules": {}}
    agg = defaultdict(list)
    for k in both:
        agg[(k[1], k[2])].append(k)
    for (rule, rep), keys in sorted(agg.items()):
        lift = [sm[k]["accuracy"] - sb[k]["accuracy"] for k in keys]
        out["rules"][f"{rule}/{rep}"] = {
            "ladders": len(keys),
            "not_compared": sum(1 for k in set(sb) | set(sm) if k[1] == rule and k[2] == rep and k not in both),
            "baseline_accuracy": mean(sb[k]["accuracy"] for k in keys),
            "mitigated_accuracy": mean(sm[k]["accuracy"] for k in keys),
            "improved": sum(1 for x in lift if x > 0), "worse": sum(1 for x in lift if x < 0),
            "baseline_monotone": mean(1.0 if sb[k]["monotone"] else 0.0 for k in keys),
            "mitigated_monotone": mean(1.0 if sm[k]["monotone"] else 0.0 for k in keys)}
    cost = {}
    for cond, pick in (("baseline", lambda v: v.spec.mitigation is None),
                       ("mitigated", lambda v: v.spec.mitigation is not None)):
        vs = [v for v in exp.variants if pick(v)]
        replies = [len(r.raw) for v in vs for t in range(trials) if (r := res.get((v.variant_id, t))) and r.raw]
        lat = [latency[(v.variant_id, t)] for v in vs for t in range(trials)
               if latency and latency.get((v.variant_id, t)) is not None]
        cost[cond] = {"prompt_chars": mean(len(v.prompt) for v in vs) if vs else None,
                      "reply_chars": mean(replies) if replies else None,
                      "latency_ms": mean(lat) if lat else None}
    out["cost"] = cost
    return out
