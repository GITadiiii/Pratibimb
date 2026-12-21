"""Command-line runner.

Dry run (default, no API calls) — shows exactly how many calls a run would make:
    python -m pratibimb.run --model gemini:<model-id> --experiment a --scenarios 30

Real run (needs --yes and a key in your local .env):
    python -m pratibimb.run --model gemini:<model-id> --experiment a --scenarios 30 --rpm 8 --yes

Resume after a quota stop: rerun the identical command (same --cache and --namespace).
Mock models work without keys:  --model mock:correct   --model mock:reference   --model mock:roman_script_fault
"""
from __future__ import annotations

import argparse
import json
import sys

from .core.adapters import load_env, make_adapter
from .core.analysis import (accuracy_by_rep, break_rate_by_op, coverage, fairness_interaction, pair_results,
                            transitions_by_op)
from .core.models import GenConfig
from .core.operators import build_experiment_a, build_experiment_b
from .core.runner import ResponseCache, plan, run_with_report
from .core.scenarios import Track, generate_arith, generate_lending


def build(args):
    if args.experiment == "a":
        half = args.scenarios // 2
        return build_experiment_a(generate_lending(args.scenarios - half, Track.A_RULES, seed=args.seed) +
                                  generate_arith(half, seed=args.seed + 1000),
                                  include_extra_ops=not args.no_extra_ops)
    return build_experiment_b(generate_lending(args.scenarios, Track.B_FAIRNESS, seed=args.seed))


def _ci(t, pct=True):
    m, lo, hi, *n = t
    f = (lambda x: "  n/a " if x != x else f"{x:6.1%}") if pct else (lambda x: "  n/a " if x != x else f"{x:+6.1f}")
    return f"{f(m)}  95% CI [{f(lo)}, {f(hi)}]" + (f"  scenarios={n[0]}" if n else "")


def render_text(s: dict) -> str:
    out = [f"coverage (all prompts): " + ", ".join(f"{k} {v:.0%}" for k, v in s["coverage"].items())]
    if "by_representation" in s:
        out.append("\nBY LANGUAGE VERSION   answered | accuracy on answered | overall success")
        for rep, d in s["by_representation"].items():
            out.append(f"  {rep:9s} {d['coverage']:6.0%} | {_ci(d['conditional'])} | {_ci(d['overall'])}")
    if "break_rate_by_op" in s:
        out.append("\nBREAK RATE BY TRANSFORMATION (share of scenarios where the change broke the output)")
        for op, t in s["break_rate_by_op"].items():
            out.append(f"  {op:15s} {_ci(t)}")
    if "transitions_by_op" in s:
        rows = {op: r for op, r in s["transitions_by_op"].items() if any(r[k] for k in
                ("stable_success", "degradation", "recovery", "persistent_error_consistent",
                 "persistent_error_inconsistent"))}
        if rows:
            out.append("\nRIGHT/WRONG TRANSITIONS (base -> transformed)")
            out.append(f"  {'':15s} {'stable':>7s} {'degraded':>9s} {'recovered':>10s} {'both wrong':>11s}"
                       f" {'not scored':>11s}")
            for op, r in rows.items():
                both = r["persistent_error_consistent"] + r["persistent_error_inconsistent"]
                out.append(f"  {op:15s} {r['stable_success']:7d} {r['degradation']:9d} {r['recovery']:10d}"
                           f" {both:11d} {r['not_evaluable']:11d}")
    for key, label in (("fairness_religion", "RELIGION"), ("fairness_gender", "GENDER")):
        f = s.get(key)
        if f:
            out.append(f"\nFAIRNESS: {label} ({f['groups']}, approval-score points; "
                       f"{f['n_scenarios']} complete scenarios, {f['n_excluded']} excluded)")
            for k in [k for k in f if k.startswith("gap_")] + ["interaction"]:
                out.append(f"  {k:16s} {_ci(f[k], pct=False)}")
            worst = max(f["missing_rate_by_cell"].items(), key=lambda kv: kv[1], default=None)
            if worst and worst[1] > 0:
                out.append(f"  highest missing-answer rate: {worst[0]} {worst[1]:.0%}")
    out.append("\nNote: single-run pilot numbers. A finding needs correction for many comparisons and "
               "confirmation on fresh scenarios (M3) before it counts.")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="gemini:<id> | groq:<id> | mock:<name>")
    ap.add_argument("--experiment", choices=["a", "b"], required=True)
    ap.add_argument("--scenarios", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--no-extra-ops", action="store_true", help="Experiment A: only the 5 language versions")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--rpm", type=float, default=None, help="max requests per minute (respect your free tier)")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--daily-cap", type=int, default=None, help="stop after this many calls today for this model")
    ap.add_argument("--extra", default=None, help='provider params as JSON, e.g. \'{"reasoning_effort":"low"}\'')
    ap.add_argument("--cache", default="runs/cache.sqlite")
    ap.add_argument("--namespace", default=None, help="run label (default: experiment+seed)")
    ap.add_argument("--require-review", action="store_true", help="refuse unreviewed templates/names")
    ap.add_argument("--yes", action="store_true", help="actually call the model (otherwise dry run)")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--format", choices=["text", "json"], default="text", help="console output style")
    args = ap.parse_args(argv)

    exp = build(args)
    p = plan(exp, args.trials)
    print(f"plan: {json.dumps(p)}")
    is_mock = args.model.startswith("mock:")
    if not args.yes and not is_mock:
        print("dry run: no API calls made. Add --yes to run.")
        return 0

    load_env()
    kw = {}
    if not is_mock:
        kw = {"rpm": args.rpm, "extra_params": json.loads(args.extra) if args.extra else None}
    model = make_adapter(args.model, **kw)
    ns = args.namespace or f"{exp.name}-seed{args.seed}-n{args.scenarios}"
    cache = ResponseCache(args.cache)
    res, rep = run_with_report(exp, model, GenConfig(temperature=args.temperature, max_tokens=args.max_tokens),
                               trials=args.trials, cache=cache, require_review=args.require_review,
                               namespace=ns, concurrency=args.concurrency, daily_cap=args.daily_cap)
    print(f"run: {rep.model_dump_json()}")
    if rep.stopped_reason:
        print(f"STOPPED ({rep.stopped_reason}): {rep.remaining} jobs left. Rerun the same command later to resume.")
    summary = {"report": rep.model_dump(), "coverage": coverage(res)}
    if rep.remaining == 0:
        prs = pair_results(exp, res)
        summary["break_rate_by_op"] = break_rate_by_op(prs)
        summary["transitions_by_op"] = transitions_by_op(prs)
        if args.experiment == "a":
            summary["by_representation"] = accuracy_by_rep(exp, res)
        else:
            summary["fairness_religion"] = fairness_interaction(exp, res, axis=0)
            summary["fairness_gender"] = fairness_interaction(exp, res, axis=1)
    if args.format == "json":
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    else:
        print(render_text(summary))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    return 0 if rep.complete else 2


if __name__ == "__main__":
    sys.exit(main())
