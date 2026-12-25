"""Replay and VERIFY a Break Certificate.

    python -m pratibimb.replay evidence/certificates/PRT-XXXX.json          # offline: full independent check
    python -m pratibimb.replay evidence/certificates/PRT-XXXX.json --live --yes   # ask the model again

Offline replay trusts nothing written in the certificate. It loads the registration from the experiment database
(write-once, the authoritative copy), rebuilds both designs, re-reads EVERY stored answer (manifest hashes over all
replies, not only the examples), recomputes discovery and confirmation exactly as the runner does, regenerates the
whole certificate and compares every field. Any difference, a missing field or a missing answer
-> "VERIFICATION FAILED", exit code 1.

Live replay first passes offline verification, then asks the model again under a fresh unique run id with the same
trials, and judges the new answers with the REGISTERED rules (same model version, BH over the registered
candidates, same direction, at least the registered meaningful effect).
"""
import argparse
import json
import sys
import uuid
from datetime import datetime  # noqa: F401  (kept importable for tooling that patches the clock)

from .core.adapters import RetryPolicy, load_env, make_adapter
from .core.evidence import (VOLATILE, Registration, build_certificate, confirm, discovery_key, experiment_hash,
                            integrity_hash, registration_id_of)
from .core.models import GenConfig
from .core.runner import ResponseCache, run_with_report
from .core.verifier import verify
from .pipeline import build_experiment, hypotheses_for, scenario_keys


def designs(c, reg):
    kind = reg.experiment if (reg.experiment in ("a", "r", "b", "d", "s")
                             or reg.experiment.startswith("m-")) else ("a" if c["hypothesis"].startswith("A:") else "b")
    n, extra_ops = reg.scenarios, bool(reg.config.get("extra_ops"))
    disc = build_experiment(kind, n, reg.discovery_seed, extra_ops=extra_ops)
    conf = build_experiment(kind, n, reg.confirm_seed, extra_ops=extra_ops, exclude=scenario_keys(disc))
    return kind, disc, conf


def load_answers(exp, cache, reg, gen, namespace):
    res, versions, missing = {}, {}, 0
    for v in exp.variants:
        for t in range(reg.trials):
            k = ResponseCache.key(reg.config["model_id"], gen, v.prompt, t, namespace, reg.request_fingerprint,
                                  reg.provenance)
            hit = cache.get(k)
            if hit is None:
                missing += 1
                continue
            res[(v.variant_id, t)] = verify(v, hit, t)
            vk = hit.resolved_model or "<unknown>"
            versions[vk] = versions.get(vk, 0) + 1
    return res, dict(sorted(versions.items())), missing


def _norm(x):
    return json.loads(json.dumps(x, sort_keys=True, ensure_ascii=False, default=str))


def _diff(a, b, path="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append(f"{path}{k}: missing from the certificate")
            elif k not in b:
                out.append(f"{path}{k}: not part of the evidence")
            else:
                out += _diff(a[k], b[k], f"{path}{k}.")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path[:-1]}: {len(a)} entries in the certificate, {len(b)} in the evidence"]
        return [x for i, (p, q) in enumerate(zip(a, b)) for x in _diff(p, q, f"{path}{i}.")]
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return []
    return [] if a == b else [f"{path[:-1]}: certificate {str(a)[:60]!r} != evidence {str(b)[:60]!r}"]


def verify_offline(c: dict, cache_path: str) -> list[str]:
    problems = []
    if not isinstance(c.get("integrity"), dict) or c["integrity"].get("hash") != integrity_hash(c):
        problems.append("integrity hash does not match the certificate contents (it was edited)")
    reg = Registration.model_validate(c["registration"])
    if registration_id_of(reg) != reg.registration_id:
        return problems + ["registration id does not match the registered plan (registration was edited)"]
    cache = ResponseCache(cache_path, read_only=True)
    try:
        return _verify_saved(c, cache_path, reg, cache, problems)
    finally:
        cache.db.close()


def _verify_saved(c, cache_path, reg, cache, problems):
    stored = cache.load_registration(reg.registration_id)
    if stored is None:
        return problems + [f"registration {reg.registration_id} is not in the experiment database {cache_path}"]
    if Registration.model_validate_json(stored).model_dump() != reg.model_dump():
        return problems + ["registration differs from the copy in the experiment database"]
    holder = cache.discovery_owner(discovery_key(reg))
    if holder is None:
        problems.append("discovery lock missing from the saved evidence")
    elif holder != reg.registration_id:
        problems.append("another confirmation plan holds the lock for this discovery")
    kind, disc, conf = designs(c, reg)
    if experiment_hash(disc) != reg.dataset_hash or experiment_hash(conf) != reg.confirm_dataset_hash:
        return problems + ["rebuilt prompts differ from the registered dataset hashes"]
    gen = GenConfig(temperature=reg.config["temperature"], max_tokens=reg.config["max_tokens"])
    ns = c["confirmation"]["namespace"]
    if not ns.endswith(f"-confirm-{reg.registration_id}"):
        return problems + ["confirmation namespace is not tied to the registration"]
    dres, dver, dmiss = load_answers(disc, cache, reg, gen, reg.namespace)
    cres, cver, cmiss = load_answers(conf, cache, reg, gen, ns)
    if dmiss or cmiss:
        return problems + [f"saved answers missing: discovery {dmiss}, confirmation {cmiss}"]
    mid, fp, prov = reg.config["model_id"], reg.request_fingerprint, reg.provenance
    if cache.manifest(disc, mid, gen, reg.trials, reg.namespace, fp, prov) != reg.discovery_manifest:
        problems.append("stored discovery answers differ from the registered manifest (an answer was changed)")
    cman = cache.manifest(conf, mid, gen, reg.trials, ns, fp, prov)
    anchored = cache.committed_manifest(ns)
    if anchored is None or cman != anchored:
        problems.append("stored confirmation answers differ from the manifest committed in the database "
                        "when the certificate was issued (an answer was changed)")
    if dver != reg.served_models:
        problems.append(f"served models in the stored discovery answers {dver} differ from the registration")
    dfam = hypotheses_for(kind, disc, dres, reg.trials, version=reg.rules_version)
    if sorted(h.name for h in dfam) != reg.family or \
            sorted(h.name for h in dfam if h.significant) != sorted(h.name for h in reg.candidates):
        problems.append("registered candidates do not follow from the stored discovery answers")
    v = next((x for x in confirm(reg, hypotheses_for(kind, conf, cres, reg.trials, version=reg.rules_version), served_confirm=cver)
              if x.name == c["hypothesis"]), None)
    if v is None:
        return problems + ["hypothesis was not a registered candidate"]
    expected = build_certificate(v, reg, confirm_seed=reg.confirm_seed, confirm_namespace=ns, served_confirm=cver,
                                 exp_conf=conf, res_conf=cres, confirmation_manifest=cman)
    given = {k: val for k, val in c.items() if k not in VOLATILE}
    problems += _diff(_norm(given), _norm(expected))
    return problems


def plain_headline(c: dict) -> str:
    """Headline for certificates made before rules v3 (they stay byte-identical; the sentence is derived here)."""
    from .core.evidence import Verdict, headline
    from .core.stats import Hypothesis
    k = set(Hypothesis.model_fields)
    pick = lambda d: Hypothesis(**{x: d[x] for x in k if x in d})  # noqa: E731
    v = Verdict(name=c["hypothesis"], question=c["finding"], unit=c["unit"], discovery=pick(c["discovery"]),
                confirmation=pick(c["confirmation"]) if "effect" in c["confirmation"] else None,
                confirmed=c["status"] == "CONFIRMED", reason=c["reason"],
                statistically_significant=c.get("statistically_significant", False),
                practically_meaningful=c.get("practically_meaningful", False))
    return headline(v, c.get("rules_version", 1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("certificate")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--cache", default=None, help="override the cache file recorded in the certificate")
    a = ap.parse_args(argv)
    try:
        c = json.load(open(a.certificate, encoding="utf-8"))
        print(f"{c.get('certificate_id')} ({c.get('status')}): {c.get('finding')}")
        problems = verify_offline(c, a.cache or c["cache_file"])
    except Exception as e:                                     # noqa: BLE001 - malformed input never crashes
        problems = [f"certificate unreadable or incomplete: {type(e).__name__}: {e}"]
    if problems:
        print("VERIFICATION FAILED:")
        for p in problems[:25]:
            print("  - " + p)
        return 1
    if c.get("synthetic"):
        print("note: SYNTHETIC certificate (mock model); it tests Pratibimb itself, not a real AI model")
    print("offline: registration, both designs, every stored answer (manifests), served models, both stages' "
          "statistics, verdict and examples regenerated from the database -> REPRODUCED exactly")
    print("in plain words: " + (c.get("headline") or plain_headline(c)))
    if not a.live:
        return 0
    if not a.yes:
        print("live replay sends prompts to the model again; add --yes to proceed")
        return 0
    load_env()
    reg = Registration.model_validate(c["registration"])
    cfg = reg.config
    gen = GenConfig(temperature=cfg["temperature"], max_tokens=cfg["max_tokens"])
    kind, _, conf = designs(c, reg)
    spec = reg.model_spec
    kw = {} if spec.startswith("mock:") else {"extra_params": cfg.get("extra"),
                                               "retry": RetryPolicy(timeout=cfg.get("timeout") or
                                                                    (300.0 if spec.startswith("ollama:") else 60.0))}
    model = make_adapter(spec, **kw)
    ns = f"REPLAY-{c['certificate_id']}-{uuid.uuid4().hex}"      # unique: never reuses an earlier replay
    res, rep = run_with_report(conf, model, gen, trials=reg.trials,
                               cache=ResponseCache(a.cache or c["cache_file"]), namespace=ns,
                               provenance=reg.provenance,
                               stop_on_substitution=not cfg.get("allow_model_substitution", False))
    if rep.stopped_reason == "model_substituted":
        print(f"LIVE REPLAY FAILED: the provider served a different model {rep.version_counts}")
        return 1
    if rep.remaining or rep.errors:
        print(f"live replay incomplete ({rep.stopped_reason or str(rep.errors) + ' errors'}); "
              f"{rep.remaining} prompts left")
        return 2
    v = next(x for x in confirm(reg, hypotheses_for(kind, conf, res, reg.trials, version=reg.rules_version), served_confirm=rep.version_counts)
             if x.name == c["hypothesis"])
    eff = v.confirmation.effect if v.confirmation else None
    print(f"live ({rep.version_counts}): effect {eff} vs certificate {c['confirmation'].get('effect')}; "
          f"registered rules -> {'STILL HOLDS' if v.confirmed else 'DOES NOT HOLD NOW'} ({v.reason})")
    return 0 if v.confirmed else 1


if __name__ == "__main__":
    sys.exit(main())
