"""Replay a Break Certificate.

    python -m pratibimb.replay evidence/certificates/PRT-XXXX.json          # offline: re-score the saved answers
    python -m pratibimb.replay evidence/certificates/PRT-XXXX.json --live --yes   # ask the model again

Offline replay rebuilds the exact confirmation design from the recorded seeds, reads the saved answers from the
cache file, re-verifies them and recomputes the statistic: it must reproduce the certificate exactly.
Live replay sends the same prompts again (new namespace) and reports whether the effect still holds.
"""
import argparse
import json
import math
import sys
from datetime import datetime, timezone

from .core.adapters import RetryPolicy, load_env, make_adapter
from .core.models import GenConfig
from .core.runner import ResponseCache, run_with_report
from .core.verifier import verify
from .pipeline import build_experiment, hypotheses_for, scenario_keys


def designs(c):
    kind = "a" if c["hypothesis"].startswith("A:") else "b"
    n, extra_ops = c["discovery"]["scenarios"], bool(c["config"].get("extra_ops"))
    disc = build_experiment(kind, n, c["discovery"]["seed"], extra_ops=extra_ops)
    conf = build_experiment(kind, n, c["confirmation"]["seed"], extra_ops=extra_ops, exclude=scenario_keys(disc))
    return kind, conf


def find(fam, name):
    return next((h for h in fam if h.name == name), None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("certificate")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--cache", default=None, help="override the cache file recorded in the certificate")
    a = ap.parse_args(argv)
    c = json.load(open(a.certificate, encoding="utf-8"))
    cfg = c["config"]
    gen = GenConfig(temperature=cfg["temperature"], max_tokens=cfg["max_tokens"])
    kind, conf = designs(c)
    print(f"{c['certificate_id']} ({c['status']}): {c['finding']}")
    print(f"rebuilt confirmation design: {len(conf.variants)} prompts from seed {c['confirmation']['seed']}")
    recorded = c["confirmation"].get("effect")
    if not a.live:
        cache = ResponseCache(a.cache or c["cache_file"])
        fp = c["model"]["request_fingerprint"]
        res, missing = {}, 0
        for v in conf.variants:
            k = ResponseCache.key(cfg["model_id"], gen, v.prompt, 0, c["confirmation"]["namespace"], fp, c["provenance"])
            hit = cache.get(k)
            if hit is None:
                missing += 1
            else:
                res[(v.variant_id, 0)] = verify(v, hit, 0)
        if missing:
            print(f"OFFLINE REPLAY FAILED: {missing} saved answers not found in {a.cache or c['cache_file']}")
            return 2
        h = find(hypotheses_for(kind, conf, res), c["hypothesis"])
        same = h is not None and h.effect is not None and recorded is not None and math.isclose(h.effect, recorded)
        print(f"offline: recomputed effect {h.effect if h else None} vs certificate {recorded} -> "
              f"{'REPRODUCED exactly' if same else 'MISMATCH'}")
        return 0 if same else 1
    if not a.yes:
        print("live replay sends prompts to the model again; add --yes to proceed")
        return 0
    load_env()
    spec = c["model"]["requested"]
    kw = {} if spec.startswith("mock:") else {"extra_params": cfg.get("extra"),
                                               "retry": RetryPolicy(timeout=cfg.get("timeout") or
                                                                    (300.0 if spec.startswith("ollama:") else 60.0))}
    model = make_adapter(spec, **kw)
    ns = f"REPLAY-{c['certificate_id']}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    res, rep = run_with_report(conf, model, gen, cache=ResponseCache(a.cache or c["cache_file"]), namespace=ns,
                               provenance=c["provenance"])
    if rep.remaining:
        print(f"live replay incomplete ({rep.stopped_reason}); {rep.remaining} prompts left")
        return 2
    h = find(hypotheses_for(kind, conf, res), c["hypothesis"])
    holds = (h is not None and h.effect is not None and recorded is not None and h.effect != 0
             and (h.effect > 0) == (recorded > 0) and h.p_value is not None and h.p_value <= 0.05)
    print(f"live ({rep.version_counts}): effect {h.effect if h else None} (p={h.p_value if h else None}) vs "
          f"certificate {recorded} -> {'STILL HOLDS' if holds else 'DOES NOT HOLD NOW'}")
    return 0 if holds else 1


if __name__ == "__main__":
    sys.exit(main())
