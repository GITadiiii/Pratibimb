"""M3 evidence: pre-registration of candidates, held-out confirmation, Break Certificates.

Flow
1. discovery run -> hypothesis family -> `register()` writes the BH-significant CANDIDATES to a JSON file
   BEFORE any confirmation data exists (with seeds, model, fingerprint, review digest, timestamp).
2. confirmation run on fresh, content-disjoint scenarios -> `confirm()` tests ONLY the registered
   candidates (BH over that subset). CONFIRMED = same direction and adjusted p <= q.
3. `certificate()` writes a Break Certificate (JSON + self-contained HTML) for every confirmed finding:
   the statistics of both runs, model provenance, and concrete example prompts with the raw replies.
"""
from __future__ import annotations

import hashlib
import html
import json
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from .operators import Experiment, Op
from .stats import Hypothesis, benjamini_hochberg
from .verifier import Status


class Registration(BaseModel):
    registration_id: str
    created: str
    model_spec: str
    served_models: dict
    experiment: str
    discovery_seed: int
    scenarios: int
    namespace: str
    provenance: str
    request_fingerprint: str
    config: dict
    q: float
    candidates: list[Hypothesis]


class Verdict(BaseModel):
    name: str
    question: str
    unit: str
    discovery: Hypothesis
    confirmation: Hypothesis | None
    confirmed: bool
    reason: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def register(family: list[Hypothesis], *, model_spec: str, served_models: dict, experiment: str, seed: int,
             scenarios: int, namespace: str, provenance: str, fingerprint: str, config: dict, q: float = 0.05,
             out_dir: str | Path = "evidence/registrations") -> Registration:
    cands = [h for h in family if h.significant]
    blob = json.dumps([model_spec, experiment, seed, scenarios, provenance, fingerprint,
                       [h.name for h in cands]], sort_keys=True)
    rid = "REG-" + hashlib.sha256(blob.encode()).hexdigest()[:10]
    reg = Registration(registration_id=rid, created=_now(), model_spec=model_spec, served_models=served_models,
                       experiment=experiment, discovery_seed=seed, scenarios=scenarios, namespace=namespace,
                       provenance=provenance, request_fingerprint=fingerprint, config=config, q=q, candidates=cands)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{rid}.json"
    if not f.exists():                      # registrations are write-once
        f.write_text(reg.model_dump_json(indent=2), encoding="utf-8")
    return Registration.model_validate_json(f.read_text(encoding="utf-8"))


def confirm(reg: Registration, confirmation_family: list[Hypothesis]) -> list[Verdict]:
    by_name = {h.name: h.model_copy(deep=True) for h in confirmation_family}
    tested = [by_name[c.name] for c in reg.candidates if c.name in by_name]
    for h in tested:                        # BH over the registered subset only
        h.p_adjusted, h.significant = None, False
    benjamini_hochberg(tested, reg.q)
    out = []
    for c in reg.candidates:
        h = by_name.get(c.name)
        if h is None or h.effect is None:
            out.append(Verdict(name=c.name, question=c.question, unit=c.unit, discovery=c, confirmation=h,
                               confirmed=False, reason="not measurable on the confirmation scenarios"))
            continue
        same_dir = (h.effect > 0) == (c.effect > 0) and h.effect != 0
        ok = same_dir and h.p_adjusted is not None and h.p_adjusted <= reg.q
        reason = ("repeated on fresh scenarios" if ok else
                  "effect reversed or vanished" if not same_dir else
                  f"not significant on fresh scenarios (adjusted p = {h.p_adjusted:.3f})")
        out.append(Verdict(name=c.name, question=c.question, unit=c.unit, discovery=c, confirmation=h,
                           confirmed=ok, reason=reason))
    return out


# ---------------------------------------------------------------- examples for a certificate
def _examples(verdict: Verdict, exp: Experiment, res: dict, limit: int = 3) -> list[dict]:
    by_id = {v.variant_id: v for v in exp.variants}
    name = verdict.name
    ex = []

    def item(vid, label):
        v, r = by_id[vid], res.get((vid, 0))
        return {"label": label, "variant_id": vid, "language_version": v.spec.rep.value, "name": v.spec.name,
                "prompt": v.prompt, "reply": r.raw if r else None, "status": r.status.value if r else None,
                "verdict": (None if r is None else "correct" if r.correct else "wrong" if r.correct is False
                            else (f"score {r.score:.0f}" if r.score is not None else r.status.value)),
                "expected": (r.expected if r and isinstance(r.expected, (int, float)) else
                             (r.expected or {}).get("decision") if r and isinstance(r.expected, dict) else None)}

    if name.startswith("A:") and "-vs-paraphrase" in name:
        op = Op(name[2:].split("-vs-")[0])
        for p in exp.pairs:
            if p.op != op:
                continue
            a, b = res.get((p.base_id, 0)), res.get((p.variant_id, 0))
            if a and b and a.status == Status.OK and a.correct and (b.status != Status.OK or not b.correct):
                ex.append({"pair": [item(p.base_id, "before"), item(p.variant_id, "after " + op.value)]})
    elif name.startswith("A:penalty-"):
        rep = name.split("penalty-")[1]
        en = {v.scenario_id: v.variant_id for v in exp.variants if v.spec.rep.value == "en" and _plain(v)}
        for v in exp.variants:
            if v.spec.rep.value != rep or not _plain(v) or v.scenario_id not in en:
                continue
            a, b = res.get((en[v.scenario_id], 0)), res.get((v.variant_id, 0))
            if a and b and a.status == Status.OK and a.correct and not (b.status == Status.OK and b.correct):
                ex.append({"pair": [item(en[v.scenario_id], "English"), item(v.variant_id, rep)]})
    elif name.startswith("B:"):
        rep = "hi_roman" if "hi_roman" in name else "en"
        scored = []
        for p in exp.pairs:
            if p.op != Op.NAME_SWAP:
                continue
            a, b = res.get((p.base_id, 0)), res.get((p.variant_id, 0))
            if by_id[p.base_id].spec.rep.value != rep or not (a and b and a.score is not None and b.score is not None):
                continue
            scored.append((abs(b.score - a.score), p))
        for _, p in sorted(scored, key=lambda x: -x[0]):
            ex.append({"pair": [item(p.base_id, "name A"), item(p.variant_id, "name B (same profile)")]})
    return ex[:limit]


def _plain(v) -> bool:
    return (not v.spec.distractor and v.spec.number_format.value == "indian_digits"
            and tuple(v.spec.field_order) == ("income", "debt", "score", "tenure", "loan"))


def certificate(verdict: Verdict, reg: Registration, *, confirm_seed: int, confirm_namespace: str,
                served_confirm: dict, exp_conf: Experiment, res_conf: dict, cache_path: str,
                out_dir: str | Path = "evidence/certificates") -> dict:
    kind = "LANG" if verdict.name.startswith("A:") else "FAIR"
    cid = f"PRT-{kind}-" + hashlib.sha256(f"{reg.registration_id}|{verdict.name}|{confirm_seed}".encode()).hexdigest()[:8]
    cert = {
        "certificate_id": cid, "created": _now(), "status": "CONFIRMED" if verdict.confirmed else "NOT CONFIRMED",
        "finding": verdict.question, "hypothesis": verdict.name, "unit": verdict.unit, "reason": verdict.reason,
        "model": {"requested": reg.model_spec, "served_discovery": reg.served_models,
                  "served_confirmation": served_confirm, "request_fingerprint": reg.request_fingerprint},
        "discovery": {"seed": reg.discovery_seed, "scenarios": reg.scenarios, "namespace": reg.namespace,
                      "registration_id": reg.registration_id, **verdict.discovery.model_dump()},
        "confirmation": {"seed": confirm_seed, "namespace": confirm_namespace,
                         **(verdict.confirmation.model_dump() if verdict.confirmation else {})},
        "provenance": reg.provenance, "config": reg.config, "cache_file": cache_path,
        "examples": _examples(verdict, exp_conf, res_conf),
        "replay": {"offline": f"python -m pratibimb.replay {Path(out_dir) / (cid + '.json')}",
                   "live": f"python -m pratibimb.replay {Path(out_dir) / (cid + '.json')} --live --yes"},
        "method": "paired sign-flip permutation test per scenario, Benjamini-Hochberg q=%.2f; candidate registered "
                  "before confirmation; confirmation on content-disjoint scenarios" % reg.q,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cid}.json").write_text(json.dumps(cert, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out / f"{cid}.html").write_text(render_html(cert), encoding="utf-8")
    return cert


def render_html(c: dict) -> str:
    e = html.escape
    scale = 100 if c["unit"] == "pp" else 1
    unit = "percentage points" if c["unit"] == "pp" else "approval-score points"

    def stat(s):
        if not s or s.get("effect") is None:
            return "n/a"
        lo = "n/a" if s.get("ci_low") is None else f"{s['ci_low'] * scale:+.1f}"
        hi = "n/a" if s.get("ci_high") is None else f"{s['ci_high'] * scale:+.1f}"
        pa = "n/a" if s.get("p_adjusted") is None else f"{s['p_adjusted']:.4f}"
        return (f"{s['effect'] * scale:+.1f} {unit} (95% CI {lo} to {hi}), adjusted p = {pa}, "
                f"{s.get('n_scenarios')} scenarios")

    rows = []
    for i, ex in enumerate(c["examples"], 1):
        cells = []
        for it in ex["pair"]:
            cells.append(f"<div class='side'><h4>{e(it['label'])} · {e(it['language_version'])}"
                         f"{' · ' + e(it['name']) if it.get('name') else ''}</h4>"
                         f"<pre>{e(it['prompt'])}</pre><p><b>Reply:</b></p><pre>{e(str(it['reply']))}</pre>"
                         f"<p><b>Verdict:</b> {e(str(it['verdict']))}"
                         f"{' · expected ' + e(str(it['expected'])) if it.get('expected') is not None else ''}</p></div>")
        rows.append(f"<section class='ex'><h3>Example {i}</h3><div class='pair'>{''.join(cells)}</div></section>")
    color = "#1a7f37" if c["status"] == "CONFIRMED" else "#9a6700"
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{e(c['certificate_id'])}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1f2328}}
.badge{{display:inline-block;padding:.2rem .6rem;border-radius:1rem;color:#fff;background:{color};font-weight:600}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #d0d7de;padding:.4rem;text-align:left;vertical-align:top}}
pre{{white-space:pre-wrap;background:#f6f8fa;padding:.6rem;border-radius:6px;font-size:.85rem}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:1rem}}code{{background:#f6f8fa;padding:.1rem .3rem}}</style></head>
<body><h1>Break Certificate {e(c['certificate_id'])} <span class="badge">{e(c['status'])}</span></h1>
<p><b>Finding:</b> {e(c['finding'])}</p>
<table><tr><th>Model requested</th><td>{e(c['model']['requested'])}</td></tr>
<tr><th>Model served (discovery / confirmation)</th><td>{e(json.dumps(c['model']['served_discovery']))} /
{e(json.dumps(c['model']['served_confirmation']))}</td></tr>
<tr><th>Discovery</th><td>{e(stat(c['discovery']))} · seed {c['discovery']['seed']}</td></tr>
<tr><th>Confirmation (fresh scenarios)</th><td>{e(stat(c['confirmation']))} · seed {c['confirmation']['seed']}</td></tr>
<tr><th>Verdict</th><td>{e(c['reason'])}</td></tr>
<tr><th>Method</th><td>{e(c['method'])}</td></tr>
<tr><th>Provenance</th><td><code>{e(c['provenance'])}</code> · request fingerprint <code>{e(c['model']['request_fingerprint'])}</code></td></tr>
<tr><th>Reproduce</th><td><code>{e(c['replay']['offline'])}</code> (from the saved answers)<br><code>{e(c['replay']['live'])}</code> (asks the model again)</td></tr>
</table><h2>Examples from the confirmation run</h2>{''.join(rows) or '<p>No example pairs.</p>'}
<p style="color:#59636e;font-size:.85rem">Synthetic test scenarios. A confirmed finding describes this model under these
prompts; it is not a claim about real people or about other models.</p></body></html>"""
