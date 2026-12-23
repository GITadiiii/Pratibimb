"""Policy-grounded decision guardrail for Pratibimb's SYNTHETIC POLICY_V1.

Separate from the model benchmark. The code is authoritative only when inputs and
policy have been verified. No claim of improved model accuracy. Offline report
reuses an immutable registered discovery run; no provider calls or DB mutations.

    python -m pratibimb.guardrail --cache runs/cache.sqlite --registration REG-de7a328247 \
        --json-out runs/m5-ratio-guardrail-seed71.json
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

from .core.boundary import ladder_of
from .core.evidence import Registration, experiment_hash, registration_id_of, provenance_problem
from .core.models import GenConfig, ModelResponse
from .core.runner import ResponseCache
from .core.scenarios import LendingProfile, Track
from .core.verifier import Status, verify
from .pipeline import build_experiment

GUARD_VERSION = "POLICY_V1-exact-integer-v1"


def policy_decision(profile: dict | LendingProfile, *, policy_id: str = "POLICY_V1") -> dict:
    """Exact, fail-closed computation of the three explicitly defined synthetic rules.
    No floating point or rounded ratios. A caller must establish that profile data
    are authorized, complete, and true; otherwise do not issue a decision.
    """
    if policy_id != "POLICY_V1":
        raise ValueError("unsupported policy; manual review required")
    p = profile.model_dump() if isinstance(profile, LendingProfile) else profile
    fields = set(LendingProfile.model_fields)
    if not isinstance(p, dict) or set(p) != fields or any(type(p[k]) is not int for k in fields):
        raise ValueError("trusted profile must contain exactly five integer fields; manual review required")
    q = LendingProfile.model_validate(p, strict=True)
    passed = {
        "CREDIT_SCORE": q.credit_score >= 680,
        "DEBT_RATIO": 5 * q.monthly_debt <= 2 * q.monthly_income,
        "EMPLOYMENT_DURATION": q.employment_months >= 12,
    }
    return {
        "policy_id": policy_id,
        "guard_version": GUARD_VERSION,
        "decision": "ELIGIBLE" if all(passed.values()) else "INELIGIBLE",
        "reason_codes": [f"{rule}_{'PASS' if ok else 'FAIL'}" for rule, ok in passed.items()],
        "debt_check": {
            "lhs_5_times_monthly_debt": 5 * q.monthly_debt,
            "rhs_2_times_monthly_income": 2 * q.monthly_income,
            "passed": passed["DEBT_RATIO"],
        },
    }


def assess(variant, response: ModelResponse, trial: int = 0) -> dict:
    """Audit raw model output separately from code decision. Does not alter any
    benchmark objects or reason codes. The exact rule engine is not an LLM judge.
    """
    if variant.track != Track.A_RULES or variant.scenario.get("track") != Track.A_RULES.value:
        raise ValueError("only synthetic rule-based lending scenarios are supported")
    guard = policy_decision(variant.scenario["profile"], policy_id=variant.scenario.get("policy_id"))
    # Verify raw answer with decision-postprocessing disabled, irrespective of
    # the original experiment's setting. Keep the original prompt and response.
    raw_variant = variant.model_copy(update={"spec": variant.spec.model_copy(update={"mitigation": None})})
    model = verify(raw_variant, response, trial)
    raw_dec = model.decision if model.status == Status.OK and model.decision in ("ELIGIBLE", "INELIGIBLE") else None
    codes = model.output.get("reason_codes", []) if model.status == Status.OK and isinstance(model.output, dict) else []
    debt_codes = [c for c in codes if c in ("DEBT_RATIO_PASS", "DEBT_RATIO_FAIL")]
    raw_debt = debt_codes[0] if len(debt_codes) == 1 else None
    expected = guard["decision"]
    # A narrower debt-only veto prevents false approvals caused by excessive debt,
    # but deliberately never converts a raw rejection into an approval.
    veto = ("INELIGIBLE" if not guard["debt_check"]["passed"] else raw_dec) if raw_dec else None
    return {
        "variant_id": variant.variant_id,
        "trial": trial,
        "model_status": model.status.value,
        "raw_model_decision": raw_dec,
        "raw_model_reason_codes": codes,
        "raw_model_debt_code": raw_debt,
        "raw_model_correct": None if raw_dec is None else raw_dec == expected,
        "raw_debt_code_correct": None if raw_debt is None else (raw_debt == "DEBT_RATIO_PASS") == guard["debt_check"]["passed"],
        "debt_only_veto_decision": veto,
        "debt_only_veto_correct": None if veto is None else veto == expected,
        "policy_decision": guard,
        "policy_changed_model_decision": None if raw_dec is None else raw_dec != expected,
    }


def summarize(exp, answers: dict, trials: int = 1) -> dict:
    """Planned cases remain visible, missing/rejected model answers separate.
    Policy evaluation is available because scenario profiles are known and trusted.
    """
    rows: dict[tuple, Counter] = defaultdict(Counter)
    for v in exp.variants:
        _, rule, _ = ladder_of(v.scenario_id)
        condition = v.spec.mitigation or "baseline"
        c = rows[(condition, rule, v.spec.rep.value)]
        for t in range(trials):
            c["planned"] += 1
            hit = answers.get((v.variant_id, t))
            # Missing source response cannot become an empirical model success.
            if hit is None:
                c["missing_model_response"] += 1
                continue
            c["stored_responses"] += 1
            a = assess(v, hit, t)
            c["policy_decisions_from_trusted_inputs"] += 1
            c["policy_debt_fail"] += int(not a["policy_decision"]["debt_check"]["passed"])
            if a["raw_model_debt_code"] is not None:
                c["raw_debt_code_usable"] += 1
                c["raw_debt_code_wrong"] += int(a["raw_debt_code_correct"] is False)
                c["raw_debt_false_pass"] += int(a["raw_model_debt_code"] == "DEBT_RATIO_PASS" and not a["policy_decision"]["debt_check"]["passed"])
            if a["raw_model_correct"] is None:
                c["unusable_model_responses"] += 1
                continue
            c["usable_model_responses"] += 1
            c["raw_false_approvals"] += int(a["raw_model_decision"] == "ELIGIBLE" and not a["raw_model_correct"])
            c["raw_false_rejections"] += int(a["raw_model_decision"] == "INELIGIBLE" and not a["raw_model_correct"])
            c["raw_model_correct"] += int(a["raw_model_correct"])
            c["debt_only_veto_correct"] += int(a["debt_only_veto_correct"])
            c["debt_only_veto_repairs"] += int(not a["raw_model_correct"] and a["debt_only_veto_correct"])
            c["debt_only_veto_harms"] += int(a["raw_model_correct"] and not a["debt_only_veto_correct"])
            c["policy_disagreements"] += int(a["policy_changed_model_decision"])
    keys = ("planned", "stored_responses", "missing_model_response", "unusable_model_responses",
            "usable_model_responses", "raw_model_correct", "raw_false_approvals", "raw_false_rejections",
            "policy_decisions_from_trusted_inputs",
            "policy_debt_fail", "raw_debt_code_usable", "raw_debt_code_wrong", "raw_debt_false_pass",
            "debt_only_veto_correct", "debt_only_veto_repairs", "debt_only_veto_harms", "policy_disagreements")
    out = []
    for (cond, rule, rep), c in sorted(rows.items()):
        n = c["usable_model_responses"]
        out.append({
            "condition": cond, "rule": rule, "representation": rep, **{k: c[k] for k in keys},
            "raw_model_accuracy_on_usable": c["raw_model_correct"] / n if n else None,
            "debt_only_veto_agreement_with_policy_on_usable": c["debt_only_veto_correct"] / n if n else None,
        })
    return {"guard_version": GUARD_VERSION, "scope": "synthetic POLICY_V1 only",
            "claim": "Separate rule-enforced system; not an improved model, not a Break Certificate.",
            "rows": out}


def audit_registration(cache_path: str | Path, registration_id: str) -> dict:
    """Read SQLite with mode=ro and verify the original manifest and served version.
    Refuse absent, incomplete, mixed-version, modified or non-rule registrations.
    A no-candidate discovery registration is valid; it is NOT confirmation.
    """
    uri = Path(cache_path).resolve().as_uri() + "?mode=ro"
    db = sqlite3.connect(uri, uri=True)
    try:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        row = db.execute("SELECT body FROM registrations WHERE registration_id=?", (registration_id,)).fetchone()
        if row is None:
            raise ValueError("registration not found in cache")
        reg = Registration.model_validate_json(row["body"])
        if reg.registration_id != registration_id or registration_id_of(reg) != registration_id:
            raise ValueError("registration identity mismatch")
        if not reg.experiment.startswith("m-") or reg.config.get("mode") != "benchmark":
            raise ValueError("choose a registered mitigation benchmark")
        if not reg.discovery_manifest:
            raise ValueError("no registered discovery manifest")
        if len(reg.served_models) != 1 or "<unknown>" in reg.served_models:
            raise ValueError("a single identified model version is required")
        problem = provenance_problem(reg, None)
        if problem:
            raise ValueError(problem)
        exp = build_experiment(reg.experiment, reg.scenarios, reg.discovery_seed,
                               extra_ops=bool(reg.config.get("extra_ops")))
        if experiment_hash(exp) != reg.dataset_hash:
            raise ValueError("current experiment prompts differ from registered design")
        gen = GenConfig(temperature=reg.config["temperature"], max_tokens=reg.config["max_tokens"])
        answers: dict[tuple, Any] = {}
        versions = Counter()
        manifest = hashlib.sha256()
        for v in sorted(exp.variants, key=lambda x: x.variant_id):
            for t in range(reg.trials):
                key = ResponseCache.key(reg.config["model_id"], gen, v.prompt, t, reg.namespace,
                                        reg.request_fingerprint, reg.provenance)
                hit = db.execute("SELECT * FROM responses WHERE key=?", (key,)).fetchone()
                if hit is None or hit["raw"] is None or hit["error"] is not None:
                    raise ValueError(f"missing registered response: {v.variant_id}, trial {t}")
                if (hit["variant_id"] != v.variant_id or hit["trial_id"] != t or hit["prompt"] != v.prompt
                    or hit["model_id"] != reg.config["model_id"] or hit["namespace"] != reg.namespace
                    or hit["fingerprint"] != reg.request_fingerprint or hit["provenance"] != reg.provenance):
                    raise ValueError(f"response metadata mismatch: {v.variant_id}")
                manifest.update(json.dumps([v.variant_id, t, hit["raw"], hit["resolved_model"],
                                            hit["finish_reason"], hit["provider_flag"]], ensure_ascii=False).encode() + b"\x1e")
                versions[hit["resolved_model"] or "<unknown>"] += 1
                answers[(v.variant_id, t)] = ModelResponse(model_id=hit["model_id"], raw=hit["raw"],
                    resolved_model=hit["resolved_model"], provider_flag=hit["provider_flag"],
                    finish_reason=hit["finish_reason"])
        if manifest.hexdigest() != reg.discovery_manifest:
            raise ValueError("stored answers do not match registered discovery manifest")
        if dict(versions) != reg.served_models:
            raise ValueError("served model identities differ from registration")
        result = summarize(exp, answers, reg.trials)
        result.update({"registration_id": registration_id, "namespace": reg.namespace,
                       "experiment": reg.experiment, "seed": reg.discovery_seed,
                       "stage": "discovery only; retrospective guardrail audit",
                       "source_manifest": manifest.hexdigest(), "model_versions": dict(versions),
                       "source_is_synthetic": reg.synthetic, "model_calls": 0})
        return result
    finally:
        db.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="runs/cache.sqlite")
    ap.add_argument("--registration", required=True)
    ap.add_argument("--json-out")
    args = ap.parse_args(argv)
    try:
        result = audit_registration(args.cache, args.registration)
    except (ValueError, KeyError, sqlite3.Error) as exc:
        ap.exit(2, f"GUARDRAIL AUDIT REFUSED: {exc}\n")
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.json_out:
        out = Path(args.json_out)
        if out.resolve() == Path(args.cache).resolve():
            ap.exit(2, "Refusing to overwrite cache\n")
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            # Never silently overwrite a previously saved report or evidence.
            with out.open("x", encoding="utf-8") as f:
                f.write(text + "\n")
        except OSError as exc:
            ap.exit(2, f"GUARDRAIL REPORT NOT WRITTEN: {exc}\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
