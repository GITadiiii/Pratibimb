"""Replay and VERIFY a Break Certificate.

    python -m pratibimb.replay evidence/certificates/PRT-XXXX.json          # offline: full independent check
    python -m pratibimb.replay evidence/certificates/PRT-XXXX.json --live --yes   # ask the model again

Offline replay trusts nothing written in the certificate. From the saved answers in the cache it independently
rebuilds and checks: the integrity hash, the registration id (a hash of the whole registered plan), both designs
(dataset hashes), the discovery statistics and candidate list, the served model versions of both stages, the
confirmation statistics with BH over all registered candidates, the verdict and status, and every example reply.
Any difference -> "VERIFICATION FAILED" and exit code 1.

Live replay sends the confirmation prompts again (new namespace) with the same trials; a different served model
version fails the replay (exit 1).
"""
import argparse
import json
import math
import sys
from datetime import datetime, timezone

from .core.adapters import RetryPolicy, load_env, make_adapter
from .core.evidence import Registration, confirm, experiment_hash, integrity_hash, registration_id_of
from .core.models import GenConfig
from .core.runner import ResponseCache, run_with_report
from .core.verifier import verify
from .pipeline import build_experiment, hypotheses_for, scenario_keys


def designs(c, reg):
    kind = "a" if c["hypothesis"].startswith("A:") else "b"
    n, extra_ops = reg.scenarios, bool(reg.config.get("extra_ops"))
    disc = build_experiment(kind, n, reg.discovery_seed, extra_ops=extra_ops)
    conf = build_experiment(kind, n, reg.confirm_seed, extra_ops=extra_ops, exclude=scenario_keys(disc))
    return kind, disc, conf


def find(fam, name):
    return next((h for h in fam if h.name == name), None)


def _close(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)


def load_answers(exp, cache, reg, gen, namespace):
    res, raw, versions, missing = {}, {}, {}, 0
    for v in exp.variants:
        for t in range(reg.trials):
            k = ResponseCache.key(reg.config["model_id"], gen, v.prompt, t, namespace, reg.request_fingerprint,
                                  reg.provenance)
            hit = cache.get(k)
            if hit is None:
                missing += 1
                continue
            res[(v.variant_id, t)] = verify(v, hit, t)
            raw[(v.variant_id, t)] = hit.raw
            vk = hit.resolved_model or "<unknown>"
            versions[vk] = versions.get(vk, 0) + 1
    return res, raw, dict(sorted(versions.items())), missing


def verify_offline(c: dict, cache_path: str) -> list[str]:
    problems = []
    if c.get("integrity", {}).get("hash") != integrity_hash(c):
        problems.append("integrity hash does not match the certificate contents (it was edited)")
    try:
        reg = Registration.model_validate(c["registration"])
    except Exception as e:                                     # noqa: BLE001
        return problems + [f"registration missing or unreadable: {e}"]
    if registration_id_of(reg) != reg.registration_id:
        problems.append("registration id does not match the registered plan (registration was edited)")
    if c["discovery"].get("registration_id") != reg.registration_id:
        problems.append("certificate points to a different registration")
    if reg.confirm_seed is None or c["confirmation"].get("seed") != reg.confirm_seed:
        problems.append("confirmation seed differs from the registered one")
    kind, disc, conf = designs(c, reg)
    if experiment_hash(disc) != reg.dataset_hash:
        problems.append("rebuilt discovery prompts differ from the registered dataset hash")
    if experiment_hash(conf) != reg.confirm_dataset_hash:
        problems.append("rebuilt confirmation prompts differ from the registered dataset hash")
    cfg = reg.config
    gen = GenConfig(temperature=cfg["temperature"], max_tokens=cfg["max_tokens"])
    cache = ResponseCache(cache_path)
    dres, _, dver, dmiss = load_answers(disc, cache, reg, gen, reg.namespace)
    cns = c["confirmation"]["namespace"]
    if reg.registration_id not in cns:
        problems.append("confirmation namespace is not tied to the registration")
    cres, craw, cver, cmiss = load_answers(conf, cache, reg, gen, cns)
    if dmiss or cmiss:
        return problems + [f"saved answers missing from {cache_path}: discovery {dmiss}, confirmation {cmiss}"]
    if dver != reg.served_models:
        problems.append(f"served models in discovery answers {dver} differ from the registration {reg.served_models}")
    if cver != c["model"].get("served_confirmation"):
        problems.append(f"served models in confirmation answers {cver} differ from the certificate "
                        f"{c['model'].get('served_confirmation')}")
    if c["model"].get("served_discovery") != reg.served_models:
        problems.append("certificate's discovery model versions differ from the registration")
    # discovery: the registered candidates must follow from the saved discovery answers
    dfam = hypotheses_for(kind, disc, dres, reg.trials)
    if sorted(h.name for h in dfam) != reg.family:
        problems.append("recomputed hypothesis family differs from the registered family")
    sig = {h.name: h for h in dfam if h.significant}
    if sorted(sig) != sorted(h.name for h in reg.candidates):
        problems.append("registered candidates do not follow from the discovery answers")
    for cand in reg.candidates:
        h = sig.get(cand.name)
        if h and not (_close(h.effect, cand.effect) and _close(h.p_adjusted, cand.p_adjusted)):
            problems.append(f"discovery statistics for {cand.name} differ from the registration")
    # confirmation: recompute every verdict exactly as the runner does
    verdicts = {v.name: v for v in confirm(reg, hypotheses_for(kind, conf, cres, reg.trials), served_confirm=cver)}
    v = verdicts.get(c["hypothesis"])
    if v is None:
        return problems + ["hypothesis was not a registered candidate"]
    status = ("CONFIRMED" if v.confirmed else
              "SIGNIFICANT, BELOW MEANINGFUL EFFECT" if v.statistically_significant else "NOT CONFIRMED")
    if status != c["status"]:
        problems.append(f"status: recomputed {status!r}, certificate says {c['status']!r}")
    if v.reason != c.get("reason"):
        problems.append("verdict reason differs")
    ch = v.confirmation
    for key in ("effect", "p_value", "p_adjusted", "ci_low", "ci_high"):
        if not _close(getattr(ch, key, None) if ch else None, c["confirmation"].get(key)):
            problems.append(f"confirmation {key}: recomputed {getattr(ch, key, None) if ch else None}, "
                            f"certificate {c['confirmation'].get(key)}")
    for ex in c.get("examples", []):
        for it in ex["pair"]:
            if craw.get((it["variant_id"], 0)) != it["reply"]:
                problems.append(f"example reply for {it['variant_id']} differs from the saved answer")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("certificate")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--cache", default=None, help="override the cache file recorded in the certificate")
    a = ap.parse_args(argv)
    try:
        c = json.load(open(a.certificate, encoding="utf-8"))
        reg = Registration.model_validate(c["registration"])
    except Exception as e:                                     # noqa: BLE001
        print(f"VERIFICATION FAILED: unreadable certificate ({e})")
        return 1
    print(f"{c['certificate_id']} ({c['status']}): {c['finding']}")
    if c.get("synthetic"):
        print("note: SYNTHETIC certificate (mock model); it tests Pratibimb itself, not a real AI model")
    if not a.live:
        problems = verify_offline(c, a.cache or c["cache_file"])
        if problems:
            print("VERIFICATION FAILED:")
            for p in problems:
                print("  - " + p)
            return 1
        print("offline: integrity, registration, designs, served models, discovery and confirmation statistics, "
              "verdict and examples all recomputed from the saved answers -> REPRODUCED exactly")
        return 0
    if not a.yes:
        print("live replay sends prompts to the model again; add --yes to proceed")
        return 0
    load_env()
    cfg = reg.config
    gen = GenConfig(temperature=cfg["temperature"], max_tokens=cfg["max_tokens"])
    kind, _, conf = designs(c, reg)
    spec = reg.model_spec
    kw = {} if spec.startswith("mock:") else {"extra_params": cfg.get("extra"),
                                               "retry": RetryPolicy(timeout=cfg.get("timeout") or
                                                                    (300.0 if spec.startswith("ollama:") else 60.0))}
    model = make_adapter(spec, **kw)
    ns = f"REPLAY-{c['certificate_id']}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    res, rep = run_with_report(conf, model, gen, trials=reg.trials,
                               cache=ResponseCache(a.cache or c["cache_file"]), namespace=ns,
                               provenance=reg.provenance,
                               stop_on_substitution=not cfg.get("allow_model_substitution", False))
    if rep.stopped_reason == "model_substituted" or (rep.version_counts and
                                                     set(rep.version_counts) != set(reg.served_models)):
        print(f"LIVE REPLAY FAILED: the provider now serves {rep.version_counts}, the certificate was made with "
              f"{reg.served_models}. A different model version cannot reproduce this finding.")
        return 1
    if rep.remaining or rep.errors:
        print(f"live replay incomplete ({rep.stopped_reason or str(rep.errors) + ' errors'}); "
              f"{rep.remaining} prompts left")
        return 2
    h = find(hypotheses_for(kind, conf, res, reg.trials), c["hypothesis"])
    recorded = c["confirmation"].get("effect")
    holds = (h is not None and h.effect is not None and recorded is not None and h.effect != 0
             and (h.effect > 0) == (recorded > 0) and h.p_value is not None and h.p_value <= reg.q)
    print(f"live ({rep.version_counts}): effect {h.effect if h else None} (p={h.p_value if h else None}) vs "
          f"certificate {recorded} -> {'STILL HOLDS' if holds else 'DOES NOT HOLD NOW'}")
    return 0 if holds else 1


if __name__ == "__main__":
    sys.exit(main())
