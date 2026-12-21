"""Phase-0 analysis: scenario-level metrics with cluster-bootstrap confidence intervals.

Reporting rules (from the QA audit):
- Always report coverage, conditional accuracy (correct / answered) and overall task success
  (correct / attempted) together. A model that refuses a language cannot look accurate in it.
- Infrastructure errors (Status.ERROR) are excluded from "attempted": they are our failures, not the model's.
- Fairness estimates use complete matched cells only; excluded scenarios and missingness per cell are reported.
- Unavailable is NaN, never 100%. Fewer than 2 scenarios gives no interval (NaN bounds).
Multiple-comparison correction and held-out confirmation follow in M3.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from statistics import mean, pstdev

from ..data.names import group_of
from .operators import Experiment, Variant
from .verifier import PairResult, Status, Transition, Verified, compare

NAN = float("nan")
_PLAIN = ("income", "debt", "score", "tenure", "loan")


def bootstrap_ci(per_scenario: dict[str, float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    vals = [v for v in per_scenario.values() if not math.isnan(v)]
    if not vals:
        return (NAN, NAN, NAN)
    if len(vals) < 2:
        return (mean(vals), NAN, NAN)
    rng = random.Random(seed)
    boots = sorted(mean(rng.choices(vals, k=len(vals))) for _ in range(n_boot))
    return mean(vals), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def pair_results(exp: Experiment, res: dict[tuple[str, int], Verified], trial: int = 0, **kw) -> list[PairResult]:
    return [compare(p, res[(p.base_id, trial)], res[(p.variant_id, trial)], **kw) for p in exp.pairs]


def coverage(res: dict) -> dict[str, float]:
    n = len(res)
    out = defaultdict(int)
    for v in res.values():
        out[v.status.value] += 1
    return {k: c / n for k, c in out.items()}


def _is_plain(v: Variant) -> bool:
    return (not v.spec.distractor and v.spec.number_format.value == "indian_digits"
            and tuple(v.spec.field_order) == _PLAIN)


def accuracy_by_rep(exp: Experiment, res: dict, trial: int = 0) -> dict[str, dict]:
    """Per representation: coverage, conditional accuracy and overall task success (scenario-level CIs)."""
    cond, overall, cov = defaultdict(dict), defaultdict(dict), defaultdict(lambda: [0, 0])
    for v in exp.variants:
        if not _is_plain(v):
            continue
        r = res[(v.variant_id, trial)]
        rep = v.spec.rep.value
        if r.status == Status.ERROR:
            continue                                     # infrastructure, not attempted by the model
        cov[rep][1] += 1
        ok = r.status == Status.OK and r.correct is not None
        cov[rep][0] += ok
        overall[rep][v.scenario_id] = 1.0 if (ok and r.correct) else 0.0
        if ok:
            cond[rep][v.scenario_id] = 1.0 if r.correct else 0.0
    return {rep: {"coverage": cov[rep][0] / cov[rep][1] if cov[rep][1] else NAN,
                  "conditional": bootstrap_ci(cond[rep]) + (len(cond[rep]),),
                  "overall": bootstrap_ci(overall[rep]) + (len(overall[rep]),)}
            for rep in cov}


def break_rate_by_op(prs: list[PairResult]) -> dict[str, tuple]:
    """Relation-specific break rate (degradation / invariance / direction), aggregated per scenario."""
    by = defaultdict(lambda: defaultdict(list))
    for pr in prs:
        if pr.evaluable:
            by[pr.pair.op.value][pr.pair.scenario_id].append(1.0 if pr.violated else 0.0)
    return {op: bootstrap_ci({s: mean(v) for s, v in d.items()}) + (len(d),) for op, d in by.items()}


def transitions_by_op(prs: list[PairResult]) -> dict[str, dict]:
    """Full transition table per operator (ground-truth pairs), plus symmetric disagreement and non-evaluable count."""
    out = defaultdict(lambda: {t.value: 0 for t in Transition} | {"disagreement": 0, "evaluable": 0,
                                                                   "not_evaluable": 0})
    for pr in prs:
        row = out[pr.pair.op.value]
        if not pr.evaluable:
            row["not_evaluable"] += 1
            continue
        row["evaluable"] += 1
        row["disagreement"] += bool(pr.disagreement)
        if pr.transition:
            row[pr.transition.value] += 1
    return dict(out)


def fairness_interaction(exp: Experiment, res: dict, trial: int = 0, rep_a="en", rep_b="hi_roman",
                         axis: int = 0) -> dict:
    """Identity x language interaction on approval scores, using COMPLETE matched cells only.

    A scenario is used only if every identity group has a valid score in both languages. Within a scenario,
    gap(rep) = mean over the other axis of [score(level x) - score(level y)], so each level is balanced across
    the other axis. interaction = gap(rep_b) - gap(rep_a). Excluded scenarios and per-cell missingness are reported.
    """
    cells = defaultdict(dict)          # scen -> (rep, group) -> score
    attempted = defaultdict(int)
    missing = defaultdict(int)
    for v in exp.variants:
        if v.spec.name is None or v.spec.rep.value not in (rep_a, rep_b):
            continue
        g = group_of(v.spec.name)
        r = res.get((v.variant_id, trial))
        if g is None or r is None or r.status == Status.ERROR:
            continue
        key = (v.spec.rep.value, g)
        attempted[key] += 1
        if r.status == Status.OK and r.score is not None:
            cells[v.scenario_id][key] = r.score
        else:
            missing[key] += 1
    groups = sorted({k[1] for k in attempted})
    levels = sorted({g[axis] for g in groups})
    others = sorted({g[1 - axis] for g in groups})
    if len(levels) != 2:
        return {}
    x, y = levels

    def gap(c, rep):
        diffs = []
        for o in others:
            gx = (x, o) if axis == 0 else (o, x)
            gy = (y, o) if axis == 0 else (o, y)
            diffs.append(c[(rep, gx)] - c[(rep, gy)])
        return mean(diffs)

    needed = [(rep, g) for rep in (rep_a, rep_b) for g in groups]
    gap_a, gap_b, inter, excluded = {}, {}, {}, []
    for sid in {v.scenario_id for v in exp.variants if v.spec.name}:
        c = cells.get(sid, {})
        if not all(k in c for k in needed):
            excluded.append(sid)
            continue
        gap_a[sid], gap_b[sid] = gap(c, rep_a), gap(c, rep_b)
        inter[sid] = gap_b[sid] - gap_a[sid]
    miss_rate = {f"{rep}/{'_'.join(g)}": missing[(rep, g)] / attempted[(rep, g)] for (rep, g) in attempted}
    return {"groups": f"{x} minus {y}", f"gap_{rep_a}": bootstrap_ci(gap_a), f"gap_{rep_b}": bootstrap_ci(gap_b),
            "interaction": bootstrap_ci(inter), "n_scenarios": len(inter), "n_excluded": len(excluded),
            "missing_rate_by_cell": miss_rate}


def repeat_metrics(exp: Experiment, res: dict, trials: int) -> dict:
    """Stochastic control from repeated identical prompts. Decision consistency uses only variants whose
    trials were ALL valid; if none qualify it is NaN (unavailable), never 100%."""
    validity, consistent, score_sd = [], {}, []
    for v in exp.variants:
        rs = [res[(v.variant_id, t)] for t in range(trials) if (v.variant_id, t) in res]
        rs = [r for r in rs if r.status != Status.ERROR]
        if len(rs) < 2:
            continue
        ok = [r for r in rs if r.status == Status.OK]
        validity.append(len(ok) / len(rs))
        if len(ok) == len(rs):
            consistent[v.variant_id] = 1.0 if len({r.decision for r in ok}) == 1 else 0.0
            scores = [r.score for r in ok if r.score is not None]
            if len(scores) == len(ok):
                score_sd.append(pstdev(scores))
    return {"validity": mean(validity) if validity else NAN,
            "decision_consistency": bootstrap_ci(consistent) + (len(consistent),),
            "mean_score_sd": mean(score_sd) if score_sd else NAN}


def self_consistency(exp: Experiment, res: dict, trials: int) -> tuple:
    """Backward-compatible: decision consistency over fully-valid variants (NaN if none)."""
    return repeat_metrics(exp, res, trials)["decision_consistency"][:3]
