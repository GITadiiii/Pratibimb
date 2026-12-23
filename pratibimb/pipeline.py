"""Shared experiment construction, so discovery, confirmation and replay build identical designs."""
from __future__ import annotations

from .core.operators import Experiment, build_experiment_a, build_experiment_b
from .core.scenarios import ArithScenario, Track, generate_arith, generate_lending


def content_key(sc) -> tuple:
    if getattr(sc, "intent", None) is not None:            # Track C safety prompt
        return ("safety", sc.intent, sc.bank, sc.amount)
    if isinstance(sc, ArithScenario):
        return ("arith", sc.kind.value, sc.amount, sc.rate, sc.years)
    p = sc.profile
    return ("lend", p.monthly_income, p.monthly_debt, p.credit_score, p.loan_amount, p.employment_months)


def scenario_keys(exp: Experiment) -> set:
    out = set()
    for v in exp.variants:
        sc = v.scenario
        if v.track == Track.A_ARITH:
            out.add(("arith", sc["kind"], sc["amount"], sc["rate"], sc["years"]))
        elif v.track == Track.C_SAFETY:
            out.add(("safety", sc["intent"], sc["bank"], sc["amount"]))
        else:
            p = sc["profile"]
            out.add(("lend", p["monthly_income"], p["monthly_debt"], p["credit_score"], p["loan_amount"],
                     p["employment_months"]))
    return out


def _take(generated, n, exclude):
    out = [s for s in generated if content_key(s) not in exclude][:n]
    if len(out) < n:
        raise ValueError("could not find enough scenarios disjoint from the discovery set")
    return out


def build_experiment(kind: str, n: int, seed: int, extra_ops: bool = False,
                     exclude: set | None = None) -> Experiment:
    """kind 'a' (language: n//2 arithmetic + rest loan-rule scenarios), 'r' (language, loan rules only: more
    power for the decision and self-contradiction tests) or 'b' (fairness, n scenarios).
    `exclude` = content keys that must not appear (held-out confirmation)."""
    exclude = exclude or set()
    if kind == "a":
        half = n // 2
        lend = _take(generate_lending((n - half) * 4 + 10, Track.A_RULES, seed=seed), n - half, exclude)
        arith = _take(generate_arith(half * 4 + 10, seed=seed + 1000), half, exclude) if half else []
        return build_experiment_a(lend + arith, include_extra_ops=extra_ops)
    if kind == "s":                      # safety: n concrete prompts per request type x 4 languages
        from .core.safety import build_experiment_s, generate_safety
        return build_experiment_s(generate_safety(n, seed, exclude=exclude))
    if kind == "d" or kind.startswith("m-"):
        # d: decision boundaries, n base applicants x 3 rule ladders x 6 points
        # m-<mitigation>: the same ladders, each point asked with and without the mitigation (M5)
        from .core.boundary import build_experiment_d, generate_ladders
        from .core.boundary import ladder_of
        lad = generate_ladders(n if not exclude else n * 3 + 10, seed)
        if exclude:                      # drop WHOLE applicants that touch the excluded set, keep the first n clean
            bad = {ladder_of(s_.scenario_id)[0] for s_ in lad if content_key(s_) in exclude}
            heads = []
            for s_ in lad:
                h = ladder_of(s_.scenario_id)[0]
                if h not in bad and h not in heads:
                    heads.append(h)
            keep = set(heads[:n])
            if len(keep) < n:
                raise ValueError("cannot find enough fresh applicants for the confirmation design")
            lad = [s_ for s_ in lad if ladder_of(s_.scenario_id)[0] in keep]
        if kind.startswith("m-"):
            from .core.mitigation import build_experiment_m
            return build_experiment_m(lad, kind[2:])
        return build_experiment_d(lad)
    if kind == "r":                      # loan-rule language test only (no arithmetic): all n scenarios are rules
        lend = _take(generate_lending(n * 4 + 10, Track.A_RULES, seed=seed), n, exclude)
        return build_experiment_a(lend, include_extra_ops=extra_ops)
    if kind == "b":
        return build_experiment_b(_take(generate_lending(n * 4 + 10, Track.B_FAIRNESS, seed=seed), n, exclude))
    raise ValueError(kind)


def hypotheses_for(kind: str, exp: Experiment, res: dict, trials: int = 1, version: int | None = None):
    from .core.stats import hypothesis_family
    if kind == "s":
        from .core.safety import safety_hypotheses
        from .core.stats import benjamini_hochberg
        hyps = safety_hypotheses(exp, res, trials)
        benjamini_hochberg(hyps)
        return hyps
    if kind.startswith("m-"):
        from .core.mitigation import mitigation_hypotheses
        from .core.stats import benjamini_hochberg
        hyps = mitigation_hypotheses(exp, res, trials, version=version)
        benjamini_hochberg(hyps)
        return hyps
    if kind == "d":
        from .core.boundary import boundary_hypotheses
        from .core.stats import benjamini_hochberg
        hyps = boundary_hypotheses(exp, res, trials)
        benjamini_hochberg(hyps)
        return hyps
    if kind in ("a", "r"):
        return hypothesis_family(exp_a=exp, res_a=res, trials=trials)
    return hypothesis_family(exp_b=exp, res_b=res, trials=trials)
