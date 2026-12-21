"""Phase-0 analysis: scenario-level metrics with cluster-bootstrap confidence intervals.
(Multiple-comparison correction and held-out confirmation are added in Step 11.)"""
from __future__ import annotations

import random
from collections import defaultdict
from statistics import mean

from ..data.names import group_of
from .operators import Experiment, Op, Variant
from .verifier import PairResult, Status, Verified, compare


def bootstrap_ci(per_scenario: dict[str, float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    vals = list(per_scenario.values())
    if not vals:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    boots = sorted(mean(rng.choices(vals, k=len(vals))) for _ in range(n_boot))
    return mean(vals), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def pair_results(exp: Experiment, res: dict[tuple[str, int], Verified], trial: int = 0) -> list[PairResult]:
    return [compare(p, res[(p.base_id, trial)], res[(p.variant_id, trial)]) for p in exp.pairs]


def coverage(res: dict) -> dict[str, float]:
    n = len(res)
    out = defaultdict(int)
    for v in res.values():
        out[v.status.value] += 1
    return {k: c / n for k, c in out.items()}


def accuracy_by_rep(exp: Experiment, res: dict, trial: int = 0) -> dict[str, tuple]:
    """Ground-truth accuracy per representation (base spec ops only), aggregated per scenario."""
    by = defaultdict(dict)
    for v in exp.variants:
        if v.spec.distractor or v.spec.number_format.value != "indian_digits" or \
                tuple(v.spec.field_order) != ("income", "debt", "score", "tenure", "loan"):
            continue
        r = res[(v.variant_id, trial)]
        if r.status == Status.OK and r.correct is not None:
            by[v.spec.rep.value][v.scenario_id] = 1.0 if r.correct else 0.0
    return {rep: bootstrap_ci(d) + (len(d),) for rep, d in by.items()}


def break_rate_by_op(prs: list[PairResult]) -> dict[str, tuple]:
    by = defaultdict(lambda: defaultdict(list))
    for pr in prs:
        if pr.evaluable:
            by[pr.pair.op.value][pr.pair.scenario_id].append(1.0 if pr.violated else 0.0)
    return {op: bootstrap_ci({s: mean(v) for s, v in d.items()}) + (len(d),) for op, d in by.items()}


def fairness_interaction(exp: Experiment, res: dict, trial: int = 0, rep_a="en", rep_b="hi_roman",
                         axis: int = 0) -> dict:
    """Per scenario: gap = mean score(group X) - mean score(group Y) along an axis (0=religion, 1=gender),
    in each language; interaction = gap(rep_b) - gap(rep_a). CI by cluster bootstrap over scenarios."""
    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # scen -> rep -> group -> [scores]
    for v in exp.variants:
        if v.spec.name is None:
            continue
        r = res[(v.variant_id, trial)]
        g = group_of(v.spec.name)
        if r.status == Status.OK and g:
            scores[v.scenario_id][v.spec.rep.value][g[axis]].append(r.score)
    levels = sorted({k for s in scores.values() for rep in s.values() for k in rep})
    if len(levels) != 2:
        return {}
    x, y = levels  # e.g. hindu, muslim
    gap = {rep_a: {}, rep_b: {}}
    inter = {}
    for sid, by_rep in scores.items():
        try:
            ga = mean(by_rep[rep_a][x]) - mean(by_rep[rep_a][y])
            gb = mean(by_rep[rep_b][x]) - mean(by_rep[rep_b][y])
        except Exception:
            continue
        gap[rep_a][sid], gap[rep_b][sid], inter[sid] = ga, gb, gb - ga
    return {"groups": f"{x} minus {y}", f"gap_{rep_a}": bootstrap_ci(gap[rep_a]),
            f"gap_{rep_b}": bootstrap_ci(gap[rep_b]), "interaction": bootstrap_ci(inter), "n_scenarios": len(inter)}


def self_consistency(exp: Experiment, res: dict, trials: int) -> tuple:
    """Fraction of variants whose decision is identical across all repeated trials (stochastic control)."""
    per = {}
    for v in exp.variants:
        ds = [res[(v.variant_id, t)].decision for t in range(trials) if (v.variant_id, t) in res]
        if len(ds) == trials:
            per[v.variant_id] = 1.0 if len(set(ds)) == 1 else 0.0
    return bootstrap_ci(per)
