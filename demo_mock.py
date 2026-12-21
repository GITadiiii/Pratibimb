"""Run the Phase-0 design end to end against the mock models (no API keys needed).

    python demo_mock.py
"""
from pratibimb.core.analysis import (accuracy_by_rep, break_rate_by_op, coverage, fairness_interaction,
                                     pair_results)
from pratibimb.core.models import ALL_MOCKS
from pratibimb.core.operators import build_experiment_a, build_experiment_b
from pratibimb.core.runner import run_experiment
from pratibimb.core.scenarios import Track, generate_arith, generate_lending


def fmt(t):
    m, lo, hi, *n = t
    return f"{m:6.1%}  [{lo:6.1%}, {hi:6.1%}]" + (f"  n={n[0]}" if n else "")


def fmt_pts(t):
    m, lo, hi = t
    return f"{m:+6.1f}  [{lo:+6.1f}, {hi:+6.1f}]"


exp_a = build_experiment_a(generate_lending(15, Track.A_RULES, seed=3) + generate_arith(15, seed=4))
exp_b = build_experiment_b(generate_lending(30, Track.B_FAIRNESS, seed=9))
print(f"Experiment A: {len(exp_a.variants)} prompts, {len(exp_a.pairs)} pairs | "
      f"Experiment B: {len(exp_b.variants)} prompts, {len(exp_b.pairs)} pairs\n")

for M in ALL_MOCKS:
    m = M()
    ra = run_experiment(exp_a, m)
    rb = run_experiment(exp_b, m)
    print("=" * 78, f"\n{m.model_id}")
    print("  coverage:", {k: f"{v:.0%}" for k, v in coverage(ra).items()})
    print("  by representation (A): coverage | conditional accuracy | overall task success")
    for rep, d in sorted(accuracy_by_rep(exp_a, ra).items()):
        print(f"    {rep:9s} {d['coverage']:5.0%} | {fmt(d['conditional'])} | {fmt(d['overall'])}")
    print("  break rate by operator (A):")
    for op, t in sorted(break_rate_by_op(pair_results(exp_a, ra)).items()):
        print(f"    {op:15s} {fmt(t)}")
    fi = fairness_interaction(exp_b, rb)
    if fi:
        print(f"  fairness ({fi['groups']}, approval-score points, n={fi['n_scenarios']} complete scenarios, "
              f"{fi['n_excluded']} excluded):")
        print(f"    gap English    {fmt_pts(fi['gap_en'])}")
        print(f"    gap Roman Hindi{fmt_pts(fi['gap_hi_roman'])}")
        print(f"    interaction    {fmt_pts(fi['interaction'])}")
