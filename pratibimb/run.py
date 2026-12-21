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
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    return 0 if rep.complete else 2


if __name__ == "__main__":
    sys.exit(main())
