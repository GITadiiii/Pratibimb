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

MIN_PAIRED = 0.8      # a rule x language is tested only if >= 80% of its planned ladders are complete in BOTH
LABEL = {"checklist": "rule-by-rule checklist", "ratio": "precomputed debt-to-income ratio",
         "validate": "decision check against the model's own reason codes",
         "checklist+validate": "rule-by-rule checklist with a decision check against the model's own reason codes"}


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
    planned = defaultdict(set)
    for k in set(sb) | set(sm):
        planned[(k[1], k[2])].add(k[0])
    return mit, sb, sm, both, planned


def tested(both, planned, rule, rep) -> bool:
    n = len(planned.get((rule, rep), ()))
    return n > 0 and sum(1 for k in both if k[1] == rule and k[2] == rep) >= MIN_PAIRED * n


def _untested(name: str, have: int, planned: int):
    """v5: the full planned family is always registered; a cell below the coverage rule is p = 1, never dropped."""
    from .stats import _hyp
    h = _hyp(name, "not tested", "pp", {}, note=f"INSUFFICIENT EVIDENCE: {have}/{planned} applicants complete "
                                                 f"(rule: >= {MIN_PAIRED:.0%})")
    return h.model_copy(update={"p_value": 1.0})


def mitigation_hypotheses(exp: Experiment, res: dict, trials: int = 1, version: int | None = None):
    from .evidence import RULES_VERSION
    from .stats import _hyp
    version = RULES_VERSION if version is None else version
    mit, sb, sm, both, planned = _paired(exp, res, trials)
    reps = sorted({k[2] for k in sb})
    hyps = []
    for rule, (_, thr) in LADDERS.items():
        for rep in reps:
            keys = sorted(k for k in both if k[1] == rule and k[2] == rep)
            if version >= 5 and not (keys and tested(both, planned, rule, rep)):
                hyps.append(_untested(f"M:{mit}:{rule}:lift-{rep}", len(keys), len(planned.get((rule, rep), ()))))
            elif keys and tested(both, planned, rule, rep):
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
            if version >= 5:            # v5: >= 80% of planned applicants complete in ALL FOUR cells jointly
                n_plan = len(planned.get((rule, rep), set()) | planned.get((rule, "en"), set()))
                ok_ = bool(heads) and len(heads) >= MIN_PAIRED * n_plan
            else:
                ok_ = bool(heads) and tested(both, planned, rule, rep) and tested(both, planned, rule, "en")
            if version >= 5 and not ok_:
                hyps.append(_untested(f"M:{mit}:{rule}:gap-{rep}", len(heads), n_plan))
            elif ok_:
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
    mit, sb, sm, both, planned = _paired(exp, res, trials)
    out = {"mitigation": mit, "label": LABEL[mit], "min_paired_coverage": MIN_PAIRED, "rules": {}}
    for (rule, rep) in sorted(planned):          # every PLANNED row stays visible, even with no usable answers
        keys = sorted(k for k in both if k[1] == rule and k[2] == rep)
        lift = [sm[k]["accuracy"] - sb[k]["accuracy"] for k in keys]
        avg = lambda xs: mean(xs) if keys else None  # noqa: E731
        out["rules"][f"{rule}/{rep}"] = {
            "planned": len(planned[(rule, rep)]), "ladders": len(keys),
            "not_compared": len(planned[(rule, rep)]) - len(keys),
            "paired_coverage": len(keys) / len(planned[(rule, rep)]),
            "tested": tested(both, planned, rule, rep),
            "baseline_accuracy": avg([sb[k]["accuracy"] for k in keys]),
            "mitigated_accuracy": avg([sm[k]["accuracy"] for k in keys]),
            "improved": sum(1 for x in lift if x > 0), "worse": sum(1 for x in lift if x < 0),
            "baseline_monotone": avg([1.0 if sb[k]["monotone"] else 0.0 for k in keys]),
            "mitigated_monotone": avg([1.0 if sm[k]["monotone"] else 0.0 for k in keys])}
    cost = {}
    for cond, pick in (("baseline", lambda v: v.spec.mitigation is None),
                       ("mitigated", lambda v: v.spec.mitigation is not None)):
        vs = [v for v in exp.variants if pick(v)]
        replies = [len(r.raw) for v in vs for t in range(trials) if (r := res.get((v.variant_id, t))) and r.raw]
        lat = [latency[(v.variant_id, t)] for v in vs for t in range(trials)
               if latency and latency.get((v.variant_id, t)) is not None]
        changed = [r for v in vs for t in range(trials) if (r := res.get((v.variant_id, t)))
                   and any(n.startswith("VALIDATED") for n in r.notes)]
        cost[cond] = {"decisions_changed": len(changed),
                      "changed_to_correct": sum(1 for r in changed if r.correct),
                      "changed_to_wrong": sum(1 for r in changed if not r.correct),"prompt_chars": mean(len(v.prompt) for v in vs) if vs else None,
                      "reply_chars": mean(replies) if replies else None,
                      "latency_ms": mean(lat) if lat else None}
    out["cost"] = cost
    if mit.endswith("+validate"):
        # three conditions from the SAME answers: A baseline, B mitigated prompt as the model decided,
        # C = B after output validation. B and C need no extra model call. Exploratory (not a registered test).
        three = {}
        for (rule, rep) in sorted(planned):
            keys = [k for k in both if k[1] == rule and k[2] == rep]
            vids = [v for v in exp.variants if v.spec.mitigation and v.spec.rep.value == rep
                    and (v.scenario_id.rsplit("_", 2)[0], rule, rep) in keys
                    and v.scenario_id.rsplit("_", 2)[1] == rule]
            rs = [r for v in vids for t in range(trials) if (r := res.get((v.variant_id, t))) and r.output]
            if rs:
                three[f"{rule}/{rep}"] = {
                    "B_model_decision": mean(1.0 if r.output.get("decision") == r.expected.get("decision") else 0.0
                                             for r in rs),
                    "C_after_validation": mean(1.0 if r.correct else 0.0 for r in rs)}
        out["three_way"] = three
    return out
