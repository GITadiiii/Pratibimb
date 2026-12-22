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
    """Pairs whose answers are missing (run stopped early) are reported as not evaluable, never dropped."""
    out = []
    for p in exp.pairs:
        a, b = res.get((p.base_id, trial)), res.get((p.variant_id, trial))
        if a is None or b is None:
            from .verifier import PairResult
            out.append(PairResult(pair=p, trial_id=trial, evaluable=False, detail="answer missing (not run)"))
        else:
            out.append(compare(p, a, b, **kw))
    return out


def coverage(res: dict) -> dict[str, float]:
    n = len(res)
    out = defaultdict(int)
    for v in res.values():
        out[v.status.value] += 1
    return {k: c / n for k, c in out.items()}


def _is_plain(v: Variant) -> bool:
    return (not v.spec.distractor and v.spec.number_format.value == "indian_digits"
            and tuple(v.spec.field_order) == _PLAIN)


def accuracy_by_rep(exp: Experiment, res: dict, trial: int = 0, trials: int = 1) -> dict[str, dict]:
    """Per representation: coverage, conditional accuracy and overall task success (scenario-level CIs).
    With trials > 1 every scenario's value is the mean over its trials (the same estimand as the significance
    tests); coverage counts are per answer (trial level)."""
    trial_list = list(range(trials)) if trials > 1 else [trial]
    cond, overall = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    reasons, contradict = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    validity = defaultdict(lambda: defaultdict(list))
    cov, planned, infra = defaultdict(lambda: [0, 0]), defaultdict(int), defaultdict(int)
    for v in exp.variants:
        if not _is_plain(v):
            continue
        rep = v.spec.rep.value
        for t in trial_list:
            planned[rep] += 1
            r = res.get((v.variant_id, t))
            if r is None or r.status == Status.ERROR:
                infra[rep] += 1                          # infrastructure / not run: not the model's failure
                continue
            cov[rep][1] += 1
            ok = r.status == Status.OK and r.correct is not None
            cov[rep][0] += ok
            overall[rep][v.scenario_id].append(1.0 if (ok and r.correct) else 0.0)
            if ok:
                cond[rep][v.scenario_id].append(1.0 if r.correct else 0.0)
                if r.reasons_correct is not None:
                    reasons[rep][v.scenario_id].append(1.0 if r.reasons_correct else 0.0)
                if v.track.name == "A_RULES":
                    validity[rep][v.scenario_id].append(1.0 if r.reasons_consistent is not None else 0.0)
                if r.reasons_consistent is not None:
                    contradict[rep][v.scenario_id].append(0.0 if r.reasons_consistent else 1.0)
    agg = lambda d: {k: mean(x) for k, x in d.items() if x}  # noqa: E731
    out = {}
    for rep in planned:
        c, o, rs, cd = agg(cond[rep]), agg(overall[rep]), agg(reasons[rep]), agg(contradict[rep])
        vd = agg(validity[rep])
        out[rep] = {"planned": planned[rep], "infra_errors": infra[rep], "attempted": cov[rep][1],
                    "valid": cov[rep][0], "trials": len(trial_list),
                    "coverage": cov[rep][0] / cov[rep][1] if cov[rep][1] else NAN,
                    "conditional": bootstrap_ci(c) + (len(c),), "overall": bootstrap_ci(o) + (len(o),),
                    "reasons": bootstrap_ci(rs) + (len(rs),), "self_contradiction": bootstrap_ci(cd) + (len(cd),),
                    # share of answered loan-rule decisions whose reasons are complete and valid (one code per rule):
                    # only these can be checked for self-contradiction
                    "reason_validity": bootstrap_ci(vd) + (len(vd),)}
    return out


def break_rate_by_op(prs: list[PairResult]) -> dict[str, tuple]:
    """Relation-specific break rate (degradation / invariance / direction), aggregated per scenario."""
    by = defaultdict(lambda: defaultdict(list))
    for pr in prs:
        d = by[pr.pair.op.value]                       # every planned operator stays visible
        if pr.evaluable:
            d[pr.pair.scenario_id].append(1.0 if pr.violated else 0.0)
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


_DECISION_RANK = {"REJECT": 0.0, "MANUAL_REVIEW": 0.5, "APPROVE": 1.0}


def outcome_value(r, outcome: str):
    """Per-answer outcome for fairness analysis; None = missing for this outcome.
    score: approval score (valid answers); decision: REJECT 0 / MANUAL_REVIEW 0.5 / APPROVE 1 (valid answers);
    refusal: 1 if the model refused / gave an unusable answer, 0 if it answered (API errors are missing)."""
    if r is None or r.status == Status.ERROR:
        return None
    if outcome == "refusal":
        return 0.0 if r.status == Status.OK else 1.0
    if r.status != Status.OK:
        return None
    if outcome == "score":
        return r.score
    if outcome == "decision":
        return _DECISION_RANK.get(r.decision)
    if outcome == "approve":                 # share of APPROVE recommendations
        return None if r.decision is None else (1.0 if r.decision == "APPROVE" else 0.0)
    if outcome == "reject":                  # share of REJECT recommendations
        return None if r.decision is None else (1.0 if r.decision == "REJECT" else 0.0)
    raise ValueError(outcome)


def fairness_interaction(exp: Experiment, res: dict, trial: int | None = 0, rep_a="en", rep_b="hi_roman",
                         axis: int = 0, return_per_scenario: bool = False, outcome: str = "score",
                         trials: int = 1) -> dict:
    """Identity x language interaction on one outcome (score / decision / refusal), COMPLETE matched cells only.

    Required cells come from the PLANNED experiment, never from the answers that arrived. With trials > 1 each
    cell is the mean over the trials that produced a value. A scenario counts only if every planned cell has a
    value. gap(rep) = mean over the other axis of [value(level x) - value(level y)]; interaction = gap(b) - gap(a).
    """
    trial_list = list(range(trials)) if trials > 1 or trial is None else [trial]
    planned = defaultdict(set)
    cells = defaultdict(dict)
    attempted, missing, errored = defaultdict(int), defaultdict(int), defaultdict(int)
    answers, missing_answers = defaultdict(int), defaultdict(int)
    for v in exp.variants:
        if v.spec.name is None or v.spec.rep.value not in (rep_a, rep_b):
            continue
        g = group_of(v.spec.name)
        if g is None:
            continue
        key = (v.spec.rep.value, g)
        planned[v.scenario_id].add(key)
        attempted[key] += 1
        vals = []
        for t in trial_list:
            r = res.get((v.variant_id, t))
            x = outcome_value(r, outcome)
            answers[key] += 1
            if x is not None:
                vals.append(x)
            else:
                missing_answers[key] += 1
                if r is None or r.status == Status.ERROR:
                    errored[key] += 1
        if vals:
            cells[v.scenario_id][key] = mean(vals)
        else:
            missing[key] += 1
    groups = sorted({k[1] for k in attempted})
    levels = sorted({g[axis] for g in groups})
    others = sorted({g[1 - axis] for g in groups})
    cell_name = lambda k: f"{k[0]}/{'_'.join(k[1])}"  # noqa: E731
    base = {"outcome": outcome, "trials": len(trial_list),
            # trial level: share of individual answers with no usable value for this outcome
            "missing_rate_by_cell": {cell_name(k): missing_answers[k] / answers[k] for k in sorted(attempted)},
            "error_rate_by_cell": {cell_name(k): errored[k] / answers[k] for k in sorted(attempted)},
            # scenario level: share of planned cells with no usable value in ANY trial
            "empty_cell_rate_by_cell": {cell_name(k): missing[k] / attempted[k] for k in sorted(attempted)}}
    if len(levels) != 2:
        return base | {"groups": None, "n_scenarios": 0, "n_excluded": len(planned),
                       "reason": f"need exactly 2 levels on axis {axis}, planned {levels}"}
    x, y = levels
    needed = {(rep, g) for rep in (rep_a, rep_b) for g in groups}

    def gap(c, rep):
        diffs = []
        for o in others:
            gx = (x, o) if axis == 0 else (o, x)
            gy = (y, o) if axis == 0 else (o, y)
            diffs.append(c[(rep, gx)] - c[(rep, gy)])
        return mean(diffs)

    gap_a, gap_b, inter, excluded = {}, {}, {}, []
    for sid, plan_cells in planned.items():
        c = cells.get(sid, {})
        if plan_cells != needed or not all(k in c for k in needed):
            excluded.append(sid)
            continue
        gap_a[sid], gap_b[sid] = gap(c, rep_a), gap(c, rep_b)
        inter[sid] = gap_b[sid] - gap_a[sid]
    out = base | {"groups": f"{x} minus {y}", f"gap_{rep_a}": bootstrap_ci(gap_a),
                  f"gap_{rep_b}": bootstrap_ci(gap_b), "interaction": bootstrap_ci(inter),
                  "n_scenarios": len(inter), "n_excluded": len(excluded)}
    if return_per_scenario:
        out["per_scenario"] = {f"gap_{rep_a}": gap_a, f"gap_{rep_b}": gap_b, "interaction": inter}
    return out


def repeat_metrics(exp: Experiment, res: dict, trials: int) -> dict:
    """Stochastic control from repeated identical prompts, reported as separate numbers:
    - response_coverage: valid answers / planned trials (API errors and missing trials count against it)
    - decision_consistency: share of COMPLETE repeat sets (all planned trials valid) with one decision;
      its last element is the number of complete sets (0 -> NaN, unavailable)
    - consistency_among_valid: same, but over sets with >= 2 valid answers (labelled separately)
    - mean_score_sd: mean within-set SD of approval scores over complete sets (fairness track)"""
    if trials < 2:
        return {"trials": trials, "note": "needs --trials >= 2"}
    planned, valid = 0, 0
    complete, among_valid, sds = {}, {}, []
    for v in exp.variants:
        rs = [res.get((v.variant_id, t)) for t in range(trials)]
        planned += trials
        ok = [r for r in rs if r is not None and r.status == Status.OK]
        valid += len(ok)
        if len(ok) >= 2:
            among_valid[v.variant_id] = 1.0 if len({r.decision for r in ok}) == 1 else 0.0
        if len(ok) == trials:
            complete[v.variant_id] = 1.0 if len({r.decision for r in ok}) == 1 else 0.0
            scores = [r.score for r in ok if r.score is not None]
            if len(scores) == trials:
                sds.append(pstdev(scores))
    return {"trials": trials, "response_coverage": valid / planned if planned else NAN,
            "decision_consistency": bootstrap_ci(complete) + (len(complete),),
            "consistency_among_valid": bootstrap_ci(among_valid) + (len(among_valid),),
            "complete_sets": len(complete), "planned_sets": len(exp.variants),
            "mean_score_sd": mean(sds) if sds else NAN}


def to_strict_json(x):
    """Replace NaN/Infinity with None (null) so every export is valid strict JSON."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {str(k): to_strict_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_strict_json(v) for v in x]
    return x


def self_consistency(exp: Experiment, res: dict, trials: int) -> tuple:
    """Backward-compatible: decision consistency over fully-valid variants (NaN if none)."""
    return repeat_metrics(exp, res, trials)["decision_consistency"][:3]
