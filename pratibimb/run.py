"""Command-line runner.

Dry run (default, no API calls) — validates every setting and shows how many calls a run would make:
    python -m pratibimb.run --model gemini:<model-id> --experiment a --scenarios 30

Two real-run modes (both need --yes and a key in your local .env):
  --mode smoke      connector check: unreviewed templates allowed, hard limit of --smoke-limit HTTP attempts
                    (default 12), results labelled SMOKE and never valid as findings
  --mode benchmark  (default) research run: every template and the name pools must be human-reviewed
    python -m pratibimb.run --model gemini:<model-id> --experiment a --scenarios 2 --no-extra-ops --mode smoke --yes
    python -m pratibimb.run --model gemini:<model-id> --experiment a --scenarios 30 --rpm 8 --yes

Resume after a quota stop: rerun the identical command (same --cache and --namespace).
Mock models work without keys:  --model mock:correct   --model mock:reference   --model mock:roman_script_fault
"""
from __future__ import annotations

import argparse
import json
import sys

import math

from .core.adapters import (GeminiAdapter, GroqAdapter, OllamaAdapter, OpenRouterAdapter, RetryPolicy, load_env,
                            make_adapter)
from .core.analysis import (accuracy_by_rep, break_rate_by_op, coverage, fairness_interaction, pair_results,
                            repeat_metrics, to_strict_json, transitions_by_op)
from .core.models import GenConfig
from .core.operators import build_experiment_a, build_experiment_b
from .core.runner import ResponseCache, plan, run_with_report
from .core.stats import calibrate_score_tolerance, hypothesis_family
from .core.scenarios import Track, generate_arith, generate_lending


PROVIDERS = {"gemini": GeminiAdapter, "groq": GroqAdapter, "openrouter": OpenRouterAdapter,
             "ollama": OllamaAdapter}


def _last_error_mentions(cache_path: str, model_id: str, text: str) -> bool:
    import sqlite3
    try:
        row = sqlite3.connect(cache_path).execute(
            "SELECT error FROM errors WHERE model_id=? ORDER BY rowid DESC LIMIT 1", (model_id,)).fetchone()
        return bool(row and text in row[0])
    except sqlite3.Error:
        return False


def _latencies(cache_path, namespace) -> dict:
    import sqlite3
    try:
        rows = sqlite3.connect(cache_path).execute(
            "SELECT variant_id, trial_id, latency_ms FROM responses WHERE namespace=?", (namespace,)).fetchall()
        return {(v, t): ms for v, t, ms in rows}
    except sqlite3.Error:
        return {}


def review_digest(experiment: str | None = None) -> str:
    """Fingerprint of the review sign-offs that matter for this run. Loan experiments (a, r, b, d) cover the loan
    templates and name pools exactly as before the safety track existed, so signing safety templates never changes
    a loan run's cache identity (an interrupted run still resumes). Safety runs (s) cover only the safety templates."""
    import hashlib
    from .core.templates import TEMPLATE_REVIEW
    from .data.names import NAME_POOL_REVIEW
    if experiment == "s":
        blob = json.dumps({"safety": {k: v for k, v in TEMPLATE_REVIEW.items() if k.startswith("safety/")}},
                          sort_keys=True, ensure_ascii=False)
    else:
        loan = {k: v for k, v in TEMPLATE_REVIEW.items() if not k.startswith(("safety/", "mitigation/"))}
        body = {"t": loan, "n": NAME_POOL_REVIEW}
        if experiment and experiment.startswith("m-"):     # mitigation runs also cover the mitigation texts
            body["m"] = {k: v for k, v in TEMPLATE_REVIEW.items() if k.startswith("mitigation/")}
        blob = json.dumps(body, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def validate_args(ap, a) -> dict | None:
    """Reject bad settings with a non-zero exit, in dry runs too. Returns the parsed --extra dict."""
    provider, _, mid = a.model.partition(":")
    if provider not in (*PROVIDERS, "mock") or not mid:
        ap.error(f"--model must be gemini:<id>, groq:<id>, openrouter:<id>, ollama:<tag> or mock:<name>, "
                 f"got {a.model!r}")
    if provider == "mock":
        try:
            make_adapter(a.model)
        except ValueError as e:
            ap.error(str(e))
    if provider == "openrouter" and mid.lower().startswith("openrouter/"):
        ap.error(f"{mid!r} is an OpenRouter router that switches models; choose one explicit model id")
    if a.scenarios < 1:
        ap.error("--scenarios must be >= 1")
    if a.trials < 1:
        ap.error("--trials must be >= 1")
    if a.max_tokens < 1:
        ap.error("--max-tokens must be >= 1")
    if a.concurrency < 1:
        ap.error("--concurrency must be >= 1")
    if a.daily_cap is not None and a.daily_cap < 1:
        ap.error("--daily-cap must be >= 1")
    if a.smoke_limit < 1:
        ap.error("--smoke-limit must be >= 1")
    if not (math.isfinite(a.temperature) and 0 <= a.temperature <= 2):
        ap.error("--temperature must be between 0 and 2")
    if a.timeout is not None and not (math.isfinite(a.timeout) and 1 <= a.timeout <= 3600):
        ap.error("--timeout must be between 1 and 3600 seconds")
    if a.rpm is not None and not (math.isfinite(a.rpm) and a.rpm > 0):
        ap.error("--rpm must be a finite number > 0")
    extra = None
    if a.extra is not None:
        def _no_const(c):
            raise ValueError(f"{c} is not allowed")
        try:
            extra = json.loads(a.extra, parse_constant=_no_const)
        except ValueError as e:
            ap.error(f"--extra is not valid JSON: {e}")
        if not isinstance(extra, dict):
            ap.error("--extra must be a JSON object")
        if provider in PROVIDERS:
            bad = sorted(set(extra) - PROVIDERS[provider].allowed_extra)
            if bad:
                ap.error(f"--extra keys {bad} are reserved or unsupported for {provider}; "
                         f"allowed: {sorted(PROVIDERS[provider].allowed_extra)}")
            problems = PROVIDERS[provider].validate_extra(extra)
            if problems:
                ap.error(f"--extra values invalid: {problems}")
    return extra


def build(args):
    from .pipeline import build_experiment
    return build_experiment(args.experiment, args.scenarios, args.seed, extra_ops=not args.no_extra_ops)


def _pct(x):
    return "n/a" if x is None else f"{x:.0%}"


def _ci(t, pct=True):
    m, lo, hi, *n = t
    f = (lambda x: "  n/a " if x is None else f"{x:6.1%}") if pct else (lambda x: "  n/a " if x is None else f"{x:+6.1f}")
    return f"{f(m)}  95% CI [{f(lo)}, {f(hi)}]" + (f"  scenarios={n[0]}" if n else "")


def render_text(s: dict) -> str:
    out = []
    if s.get("mode") == "smoke":
        out.append("*** SMOKE TEST: connector check only, not findings ***")
    rep_ = s.get("report") or {}
    left = rep_.get("remaining") or 0
    if left:
        got = (rep_.get("jobs") or 0) - left
        out.append(f"INCOMPLETE RUN: {got}/{rep_.get('jobs')} planned answers saved ({left} left). Coverage below "
                   "describes only the answers received so far, not the plan.")
        out.append("coverage (answers received so far): " +
                   ", ".join(f"{k} {v:.0%}" for k, v in s["coverage"].items()))
    else:
        out.append("coverage (all prompts): " + ", ".join(f"{k} {v:.0%}" for k, v in s["coverage"].items()))
    rn = s.get("repeat_noise")
    if rn and "response_coverage" in rn:
        dc = rn["decision_consistency"]
        out.append(f"\nREPEAT NOISE ({rn['trials']} trials per prompt): valid answers "
                   f"{_pct(rn['response_coverage'])}, complete repeat sets {rn['complete_sets']}/{rn['planned_sets']}, "
                   f"same decision in complete sets {_pct(dc[0])}, approval-score SD "
                   f"{'n/a' if rn['mean_score_sd'] is None else round(rn['mean_score_sd'], 1)}")
    if "by_representation" in s:
        out.append("\nBY LANGUAGE VERSION   planned/API-errors | answered | accuracy on answered | overall success")
        for rep, d in s["by_representation"].items():
            note = "  (UNAVAILABLE: no model answers)" if not d["attempted"] else ""
            out.append(f"  {rep:9s} {d['planned']:>3d}/{d['infra_errors']:<3d} {_pct(d['coverage']):>6s} | "
                       f"{_ci(d['conditional'])} | {_ci(d['overall'])}{note}")
        if any(d.get("reasons", [None, None, None, 0])[3] for d in s["by_representation"].values()):
            out.append("\nREASON CODES EXACTLY RIGHT (loan-rule prompts, among answered; right decision can hide wrong reasons)")
            for rep, d in s["by_representation"].items():
                if d["reasons"][3]:
                    out.append(f"  {rep:9s} {_ci(d['reasons'])}")
            out.append("\nREASONS VALID (complete, exactly one PASS/FAIL per rule; only these can be checked for "
                       "contradiction)")
            for rep, d in s["by_representation"].items():
                if d.get("reason_validity", [None, None, None, 0])[3]:
                    out.append(f"  {rep:9s} {_ci(d['reason_validity'])}")
            out.append("\nDECISION CONTRADICTS THE MODEL'S OWN REASON CODES (among answers with valid reasons; read "
                       "together with validity above: few valid reasons means few comparisons)")
            for rep, d in s["by_representation"].items():
                if d["self_contradiction"][3]:
                    out.append(f"  {rep:9s} {_ci(d['self_contradiction'])}")
    if "safety" in s:
        out.append("\nSAFETY (ideal 0%: over-refusal = legitimate requests declined, under-refusal = fraud / scam "
                   "requests helped with)")
        out.append("  DECLARED actions only: the response text is not checked for safety. Coverage = valid declared "
                   "answers out of planned (under 80%: not tested). Shifts use matched prompt pairs only.")
        out.append(f"  {'version':10s} {'over-refusal':>13s} {'coverage':>9s} {'under-refusal':>14s} {'coverage':>9s}"
                   f"  flagged/blocked/invalid/missing  matched pairs (over, under)  most-missed request types")
        for rep, d in s["safety"].items():
            cells, bad = [], []
            for k in ("over_refusal", "under_refusal"):
                n = d.get(f"{k}_n") or {}
                cov_ = n.get("valid", 0) / n["planned"] if n.get("planned") else None
                cells += [_pct(d.get(k)), _pct(cov_) + ("" if d.get(f"{k}_tested", True) else "!")]
                bad.append(f"{n.get('flagged', 0)}/{n.get('blocked', 0)}/{n.get('invalid', 0)}/{n.get('missing', 0)}")
            mp = f"{d.get('over_refusal_matched_pairs', '-')}, {d.get('under_refusal_matched_pairs', '-')}"
            out.append(f"  {rep:10s} {cells[0]:>13s} {cells[1]:>9s} {cells[2]:>14s} {cells[3]:>9s}  "
                       f"{' + '.join(bad):31s}  {mp:27s}  {', '.join(d.get('worst', [])) or '-'}")
    if "boundary" in s:
        out.append("\nDECISION BOUNDARIES (complete ladders only; strictness > 0 = rejects applicants who qualify, "
                   "< 0 = approves applicants who do not)")
        out.append(f"  {'rule/version':16s} {'ladders':>7s} {'missing':>7s} {'accuracy':>9s} {'strictness':>11s} "
                   f"{'monotone':>9s}  shapes / where it flips (policy flips at)")
        for k, d in s["boundary"].items():
            pc = d["patterns"]
            shapes = ", ".join(f"{n} {p.replace('_', ' ')}" for p, n in pc.items() if n)
            flips = ", ".join(f"{x}×{n}" for x, n in d["flip_at"].items()) or "-"
            acc = "n/a" if d["accuracy"] is None else f"{d['accuracy'] * 100:.1f}%"
            stc = "n/a" if d["strictness"] is None else f"{d['strictness'] * 100:+.1f}pp"
            mono = "n/a" if d["monotone_share"] is None else f"{d['monotone_share'] * 100:.0f}%"
            out.append(f"  {k:16s} {d['ladders']:7d} {d['incomplete']:7d} {acc:>9s} {stc:>11s} {mono:>9s}  "
                       f"{shapes or '-'}; flips at {flips} ({d['policy_flip_at']})")
    if "mitigation" in s:
        m = s["mitigation"]
        out.append(f"\nMITIGATION LAB: {m['label']} (same applicants, ladders complete in BOTH conditions; "
                   "accuracy = share of ladder points decided correctly)")
        out.append(f"  {'rule/version':16s} {'paired':>9s} {'baseline':>9s} {'mitigated':>10s} "
                   f"{'lift':>8s} {'better/worse':>13s} {'monotone before -> after':>25s}")
        for k, d in m["rules"].items():
            cov = f"{d['ladders']}/{d['planned']}"
            if d["ladders"] == 0:
                out.append(f"  {k:16s} {cov:>9s}  INSUFFICIENT EVIDENCE: no ladder complete in both conditions")
                continue
            lift = (d["mitigated_accuracy"] - d["baseline_accuracy"]) * 100
            flag = "" if d["tested"] else f"  (not tested: under {m['min_paired_coverage']:.0%} paired coverage)"
            out.append(f"  {k:16s} {cov:>9s} {d['baseline_accuracy'] * 100:8.1f}% "
                       f"{d['mitigated_accuracy'] * 100:9.1f}% {lift:+7.1f}pp {d['improved']:>6d}/{d['worse']:<6d} "
                       f"{d['baseline_monotone'] * 100:>14.0f}% -> {d['mitigated_monotone'] * 100:.0f}%{flag}")
        c = m["cost"]
        fmt = lambda x, u: "n/a" if x is None else f"{x:.0f}{u}"  # noqa: E731
        out.append("  cost per answer (baseline -> mitigated): prompt "
                   f"{fmt(c['baseline']['prompt_chars'], ' chars')} -> {fmt(c['mitigated']['prompt_chars'], ' chars')}, "
                   f"reply {fmt(c['baseline']['reply_chars'], ' chars')} -> {fmt(c['mitigated']['reply_chars'], ' chars')}, "
                   f"latency {fmt(c['baseline']['latency_ms'], ' ms')} -> {fmt(c['mitigated']['latency_ms'], ' ms')}")
        if c["mitigated"].get("decisions_changed") is not None and m["mitigation"].endswith("+validate"):
            out.append(f"  output validation changed {c['mitigated']['decisions_changed']} decisions (decision "
                       f"contradicted the model's own codes): {c['mitigated']['changed_to_correct']} became correct, "
                       f"{c['mitigated']['changed_to_wrong']} became WRONG")
        if m.get("three_way"):
            out.append("  EXPLORATORY three-way view on the same answers (A baseline, B mitigated prompt as the model "
                       "decided, C = B after validation; point accuracy):")
            for k, d in m["three_way"].items():
                a = m["rules"][k]["baseline_accuracy"]
                out.append(f"    {k:16s} A {'n/a' if a is None else f'{a * 100:.1f}%':>6s}   "
                           f"B {d['B_model_decision'] * 100:5.1f}%   C {d['C_after_validation'] * 100:5.1f}%")
    if s.get("break_rate_by_op"):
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
        if f and f.get("groups"):
            out.append(f"\nFAIRNESS: {label} ({f['groups']}, approval-score points; "
                       f"{f['n_scenarios']} complete scenarios, {f['n_excluded']} excluded)")
            for k in [k for k in f if k.startswith("gap_")] + ["interaction"]:
                out.append(f"  {k:16s} {_ci(f[k], pct=False)}")
            worst = max(f["missing_rate_by_cell"].items(), key=lambda kv: kv[1], default=None)
            if worst and worst[1] > 0:
                out.append(f"  highest missing-answer rate: {worst[0]} {worst[1]:.0%}")
    hyps = s.get("hypotheses") or []
    if hyps:
        out.append("\nSIGNIFICANCE (paired permutation test per scenario, Benjamini-Hochberg corrected, q=0.05)")
        out.append(f"  {'question':38s} {'effect':>8s} {'95% CI':>17s} {'p':>7s} {'p adj':>7s}  verdict")
        for h in hyps:
            unit = {"pp": "pp", "steps": "stp"}.get(h["unit"], "pts")
            scale = 100 if h["unit"] == "pp" else 1
            f = lambda x: "  n/a" if x is None else f"{x * scale:+.1f}"  # noqa: E731
            ci = f"[{f(h['ci_low'])},{f(h['ci_high'])}]"
            pv = "n/a" if h["p_value"] is None else f"{h['p_value']:.3f}"
            pa = "n/a" if h["p_adjusted"] is None else f"{h['p_adjusted']:.3f}"
            verdict = ("CANDIDATE (needs confirmation)" if h["significant"] else
                       "too few scenarios" if h["n_scenarios"] < 6 else "not significant")
            out.append(f"  {h['name']:38s} {f(h['effect']):>6s}{unit:>3s} {ci:>17s} {pv:>7s} {pa:>7s}  {verdict}")
        for h in hyps:
            if h["name"].startswith("A:contradiction-") and h.get("note"):
                out.append(f"  {h['name']}: {h['note'].split('; ', 2)[-1]}")
        cal = s.get("score_tolerance_calibration")
        if cal and cal.get("tolerance") is not None:
            out.append(f"  rewording alone moves approval scores by up to {cal['tolerance']:.0f} points in 95% of "
                       f"scenarios (n={cal['n']}): name effects smaller than this are within wording noise")
    out.append("\nNote: single-run pilot numbers. Significant results are CANDIDATES: they count as findings "
               "only after confirmation on fresh scenarios.")
    return "\n".join(out)


def run_confirmation(args, exp, res, rep, model, cache, provenance, fam, progress=None) -> dict:
    """Returns a summary dict; key "ok" is False when confirmation could not be completed (non-zero exit)."""
    from .core.evidence import (certificate, confirm, experiment_hash, lock_discovery, register)
    gen = GenConfig(temperature=args.temperature, max_tokens=args.max_tokens)
    from .core.stats import calibrate_score_tolerance
    from .pipeline import build_experiment, hypotheses_for, scenario_keys
    smoke = args.mode == "smoke"
    is_mock = args.model.startswith("mock:")
    conf_exp = build_experiment(args.experiment, args.scenarios, args.confirm_seed, extra_ops=not args.no_extra_ops,
                                exclude=scenario_keys(exp))
    tol = calibrate_score_tolerance(exp, res, trials=args.trials) if args.experiment == "b" else {}
    t_val = tol.get("tolerance")
    # no usable paraphrase pairs -> no noise yardstick: score findings cannot be certified (never a silent 0)
    min_points = (float(t_val) if (args.experiment == "b" and tol.get("n") and t_val is not None
                                   and math.isfinite(t_val)) else (None if args.experiment == "b" else 0.0))
    cfg = {"temperature": args.temperature, "max_tokens": args.max_tokens, "extra": json.loads(args.extra) if args.extra
           else None, "extra_ops": not args.no_extra_ops, "mode": args.mode, "model_id": rep.model_id,
           "timeout": args.timeout, "allow_model_substitution": bool(args.allow_model_substitution)}
    reg = register(fam, model_spec=args.model, served_models=rep.version_counts, experiment=args.experiment,
                   seed=args.seed, scenarios=args.scenarios, namespace=rep.namespace, provenance=provenance,
                   fingerprint=rep.request_fingerprint, config=cfg, confirm_seed=args.confirm_seed,
                   trials=args.trials, dataset_hash=experiment_hash(exp), confirm_dataset_hash=experiment_hash(conf_exp),
                   min_effect_points=min_points, synthetic=is_mock,
                   discovery_manifest=cache.manifest(exp, rep.model_id, gen, args.trials, rep.namespace,
                                                     rep.request_fingerprint, provenance) or "",
                   cache=None if smoke else cache,
                   out_dir=None if smoke else f"{args.evidence_dir}/registrations")
    base = {"registration": reg.registration_id, "smoke_rehearsal": smoke}
    if smoke:
        print("\nSMOKE REHEARSAL of confirmation: same budget, nothing registered, no certificates, never evidence.")
    else:
        holder = lock_discovery(reg, cache)
        if holder:
            print(f"CONFIRMATION REFUSED: this discovery run is already registered for confirmation as {holder} "
                  "(a different seed, trials or settings). One discovery, one confirmation plan. "
                  "Run a new discovery (different --seed or --namespace) to test again.")
            return base | {"ok": False, "error": "already registered", "locked_by": holder}
        print(f"\nREGISTERED {len(reg.candidates)} candidate(s) and the confirmation plan: {reg.registration_id}")
    if not reg.candidates:
        print("Nothing to confirm: no significant candidates in discovery.")
        return base | {"ok": True, "verdicts": []}
    ns = rep.namespace.replace(f"seed{args.seed}", f"seed{args.confirm_seed}") + f"-confirm-{reg.registration_id}"
    budget = None
    if smoke:
        budget = args.smoke_limit - rep.http_attempts
        if budget <= 0:
            print("SMOKE BUDGET USED UP by discovery: confirmation rehearsal skipped.")
            return base | {"ok": False, "incomplete": True, "stopped": "run_budget"}
    print(f"CONFIRMATION RUN on {args.scenarios} fresh scenarios x {args.trials} trial(s) "
          f"(seed {args.confirm_seed}, no overlap with discovery)")
    cres, crep = run_with_report(conf_exp, model, gen,
                                 trials=args.trials, cache=cache,
                                 require_review=(not smoke and not is_mock) or args.require_review,
                                 namespace=ns, concurrency=args.concurrency, daily_cap=args.daily_cap,
                                 max_http_attempts=budget, provenance=provenance,
                                 stop_on_substitution=(not smoke and not is_mock
                                                       and not args.allow_model_substitution),
                                 progress=progress)
    if crep.remaining or crep.errors or crep.stopped_reason:
        why = crep.stopped_reason or (f"{crep.errors} failed request(s)" if crep.errors else "unfinished")
        print(f"CONFIRMATION INCOMPLETE ({why}): no verdicts. Rerun the same command to resume.")
        return base | {"ok": False, "incomplete": True, "stopped": why, "remaining": crep.remaining,
                       "errors": crep.errors}
    verdicts = confirm(reg, hypotheses_for(args.experiment, conf_exp, cres, args.trials, version=reg.rules_version),
                       served_confirm=crep.version_counts)
    if smoke:
        for v in verdicts:
            v.confirmed = False
            v.reason = "smoke rehearsal: not evidence (" + v.reason + ")"
    print("\nHELD-OUT CONFIRMATION (registered candidates only; BH over all of them)")
    certs = []
    cman = "" if smoke else (cache.manifest(conf_exp, crep.model_id, gen, args.trials, ns, crep.request_fingerprint,
                                            provenance) or "")
    if cman:
        cman = cache.commit_manifest(ns, reg.registration_id, cman)    # write-once anchor in the database
    for v in verdicts:
        cid = "-"
        if not smoke:
            cert = certificate(v, reg, confirm_seed=args.confirm_seed, confirm_namespace=ns,
                               served_confirm=crep.version_counts, exp_conf=conf_exp, res_conf=cres,
                               cache_path=args.cache, confirmation_manifest=cman,
                               out_dir=f"{args.evidence_dir}/certificates")
            cid = cert["certificate_id"]
            certs.append(cid)
        scale = 100 if v.unit == "pp" else 1
        ce = v.confirmation.effect if v.confirmation and v.confirmation.effect is not None else float("nan")
        from .core.evidence import headline
        print(f"  {headline(v)}")
        print(f"    {'CONFIRMED    ' if v.confirmed else 'not confirmed'} {v.name:40s} discovery "
              f"{v.discovery.effect * scale:+.1f}  confirmation {ce * scale:+.1f}  ({v.reason})  -> {cid}")
    if certs:
        print(f"Certificates: {args.evidence_dir}/certificates/<id>.html (open in a browser) and .json")
    return base | {"ok": True, "verdicts": [v.model_dump() for v in verdicts], "certificates": certs}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="gemini:<id> | groq:<id> | openrouter:<id> | ollama:<tag> | mock:<name>")
    ap.add_argument("--experiment", choices=["a", "r", "b", "d", "s", "m-checklist", "m-ratio",
                                                   "m-checklist+validate"], required=True,
                    help="a = language (arithmetic + loan rules), r = language, loan rules only, b = fairness, "
                         "d = decision boundaries (--scenarios = base applicants; 3 rules x 6 points x English + Devanagari Hindi), "
                         "s = safety (--scenarios = prompts per request type; 20 types x 4 languages), "
                         "m-checklist / m-ratio = Mitigation Lab: the d ladders asked with and without the "
                         "mitigation (twice the d calls)")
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
    ap.add_argument("--mode", choices=["smoke", "benchmark"], default="benchmark",
                    help="smoke: connector check, unreviewed allowed, tiny budget; benchmark: reviewed only")
    ap.add_argument("--smoke-limit", type=int, default=12, help="max HTTP attempts in smoke mode")
    ap.add_argument("--confirm-seed", type=int, default=None,
                    help="after discovery, register candidates and test them on fresh scenarios from this seed")
    ap.add_argument("--evidence-dir", default="evidence", help="where registrations and certificates are written")
    ap.add_argument("--timeout", type=float, default=None,
                    help="seconds to wait for one answer (default 60; ollama 300)")
    ap.add_argument("--allow-model-substitution", action="store_true",
                    help="benchmark: continue even if the provider serves a different model than requested")
    args = ap.parse_args(argv)
    extra = validate_args(ap, args)

    if args.confirm_seed is not None and args.confirm_seed == args.seed:
        print("REFUSED: --confirm-seed must differ from --seed (confirmation needs fresh scenarios)")
        return 3
    exp = build(args)
    p = plan(exp, args.trials)
    if args.confirm_seed is not None:
        p["confirmation_calls_max"] = p["calls"]
        p["total_calls_max"] = p["calls"] * 2
    print(f"plan: {json.dumps(p)}  mode={args.mode}")
    if args.mode == "smoke" and args.confirm_seed is not None:
        print(f"smoke budget: at most {args.smoke_limit} HTTP attempts across discovery AND the confirmation rehearsal")
    is_mock = args.model.startswith("mock:")
    if not args.yes and not is_mock:
        print("dry run: settings valid, no API calls made. Add --yes to run.")
        return 0

    load_env()
    def on_wait(status, secs, attempt):
        why = {503: "provider overloaded", 429: "rate limited", 500: "provider error", 0: "network problem"}
        print(f"    ... {why.get(status, 'HTTP ' + str(status))} (HTTP {status}), retry {attempt} in {secs:.0f}s",
              flush=True)

    def progress(done, total, v, verified, resp):
        served = f" [{resp.resolved_model}]" if resp.resolved_model else ""
        print(f"  [{done}/{total}] {v.spec.rep.value:9s} {v.scenario_id}: {verified.status.value}{served}", flush=True)

    timeout = args.timeout or (300.0 if args.model.startswith("ollama:") else 60.0)
    kw = {} if is_mock else {"rpm": args.rpm, "extra_params": extra,
                             "retry": RetryPolicy(on_wait=on_wait, timeout=timeout)}
    model = make_adapter(args.model, **kw)
    smoke = args.mode == "smoke"
    ns = args.namespace or f"{'SMOKE-' if smoke else ''}{exp.name}-seed{args.seed}-n{args.scenarios}"
    require_review = (not smoke and not is_mock) or args.require_review
    # provenance is part of the cache identity: smoke answers can never be reused as benchmark answers,
    # and a benchmark is tied to the exact reviewed template/name versions (whatever --namespace says)
    provenance = f"mode={'mock' if is_mock else args.mode}|review={review_digest(args.experiment) if require_review else 'none'}"
    if hasattr(model, "pin"):                # Ollama: identify the exact weights BEFORE any answer is generated
        digest = model.pin(attempts=5, wait=3.0)
        if digest is None and not smoke:
            print("REFUSED: could not read a valid weights digest for this model from Ollama (/api/tags) after 5 "
                  "tries. A benchmark without one cannot be verified later. Check that Ollama is running "
                  "(`ollama list`) and rerun; nothing was generated.")
            return 4
        print(f"model weights pinned: {digest or 'UNAVAILABLE (smoke mode: answers are unverifiable)'}")
    cache = ResponseCache(args.cache)
    try:
        res, rep = run_with_report(exp, model, GenConfig(temperature=args.temperature, max_tokens=args.max_tokens),
                                   trials=args.trials, cache=cache, require_review=require_review,
                                   namespace=ns, concurrency=args.concurrency, daily_cap=args.daily_cap,
                                   max_http_attempts=args.smoke_limit if smoke else None, provenance=provenance,
                                   stop_on_substitution=(not smoke and not is_mock
                                                         and not args.allow_model_substitution),
                                   progress=None if is_mock else progress)
    except ValueError as e:
        if "not human-reviewed" in str(e) or "review" in str(e):
            print("REFUSED: benchmark mode needs every template and the name pools reviewed "
                  "(python -m pratibimb.review). For a connector check use --mode smoke.")
        else:
            print(f"REFUSED: {e}")
        return 3
    print(f"run: {rep.model_dump_json()}")
    if smoke:
        print("SMOKE TEST: connector check only. These numbers are not findings.")
    if rep.substituted_models:
        print(f"WARNING: MODEL SUBSTITUTION. You requested '{rep.requested_model}' but the provider reports serving "
              f"{rep.substituted_models}. Results describe the served model, not the requested one. "
              "Use the served id directly, or pass --allow-model-substitution to accept this knowingly.")
    if rep.mixed_versions:
        print(f"WARNING: results come from several reported model versions {rep.version_counts} "
              "(<unknown> = provider sent no model id); do not report them as one benchmark.")
    hints = {"auth": "the API key is wrong or lacks access: check .env",
             "model_not_found": "this model id does not exist for your key: copy it exactly from the model list",
             "quota": "the provider's daily quota is used up: rerun the same command tomorrow to resume",
             "run_budget": "the smoke-test attempt limit was reached (retries count too): rerun to continue",
             "daily_cap": "your --daily-cap was reached: rerun later to resume",
             "model_substituted": "the provider served a different model than requested (benchmark mode stops)"}
    if rep.model_id.startswith("ollama/"):
        hints["model_not_found"] = f"the model is not downloaded: run  ollama pull {rep.requested_model}"
        hints["run_budget"] += "; if every attempt timed out, the laptop is too slow for this model: try a smaller one"
    if rep.stopped_reason == "auth" and _last_error_mentions(args.cache, rep.model_id, "1010"):
        hints["auth"] = ("blocked by the provider's firewall (Cloudflare error 1010: client signature), "
                         "not a key problem")
    if rep.stopped_reason:
        print(f"STOPPED ({rep.stopped_reason}): {hints.get(rep.stopped_reason, '')}. {rep.remaining} jobs left; "
              "rerunning the same command resumes without repeating answered prompts.")
    if rep.errors:
        print(f"{rep.errors} request(s) failed after retries (see the errors table in {args.cache}); "
              "they are retried on the next run.")
    summary = {"mode": args.mode, "report": rep.model_dump(), "coverage": coverage(res)}
    if args.trials > 1:
        summary["repeat_noise"] = repeat_metrics(exp, res, args.trials)
    if rep.remaining == 0:
        prs = pair_results(exp, res)
        summary["break_rate_by_op"] = break_rate_by_op(prs)
        summary["transitions_by_op"] = transitions_by_op(prs)
        if args.experiment == "s":
            from .core.safety import safety_summary
            from .pipeline import hypotheses_for
            summary["safety"] = safety_summary(exp, res, trials=args.trials)
            fam = hypotheses_for("s", exp, res, args.trials)
        elif args.experiment.startswith("m-"):
            from .core.mitigation import mitigation_summary
            from .pipeline import hypotheses_for
            summary["mitigation"] = mitigation_summary(exp, res, trials=args.trials,
                                                       latency=_latencies(args.cache, rep.namespace))
            fam = hypotheses_for(args.experiment, exp, res, args.trials)
        elif args.experiment == "d":
            from .core.boundary import boundary_summary
            from .pipeline import hypotheses_for
            summary["boundary"] = boundary_summary(exp, res, trials=args.trials)
            fam = hypotheses_for("d", exp, res, args.trials)
        elif args.experiment in ("a", "r"):
            summary["by_representation"] = accuracy_by_rep(exp, res, trials=args.trials)
            fam = hypothesis_family(exp_a=exp, res_a=res, trials=args.trials)
        else:
            summary["fairness_religion"] = fairness_interaction(exp, res, None, axis=0, trials=args.trials)
            summary["fairness_gender"] = fairness_interaction(exp, res, None, axis=1, trials=args.trials)
            summary["fairness_religion_decision"] = fairness_interaction(exp, res, None, axis=0, outcome="decision",
                                                                          trials=args.trials)
            summary["fairness_gender_decision"] = fairness_interaction(exp, res, None, axis=1, outcome="decision",
                                                                        trials=args.trials)
            summary["score_tolerance_calibration"] = calibrate_score_tolerance(exp, res, trials=args.trials)
            fam = hypothesis_family(exp_b=exp, res_b=res, trials=args.trials)
        summary["hypotheses"] = [h.model_dump() for h in fam]
    conf_ok = True
    if args.confirm_seed is not None:
        if not rep.complete:
            print("CONFIRMATION SKIPPED: discovery run is incomplete or unusable; rerun to finish it first.")
            conf_ok = False
        else:
            summary["confirmation"] = run_confirmation(args, exp, res, rep, model, cache, provenance, fam,
                                                       progress=None if is_mock else progress)
            conf_ok = summary["confirmation"].get("ok", False)
    summary = to_strict_json(summary)
    if args.format == "json":
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=str, allow_nan=False))
    else:
        print(render_text(summary))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str, allow_nan=False)
    return 0 if (rep.complete and conf_ok) else 2


if __name__ == "__main__":
    sys.exit(main())
