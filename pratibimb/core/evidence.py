"""M3 evidence: pre-registration of candidates, held-out confirmation, Break Certificates.

Flow
1. discovery run -> hypothesis family -> `register()` writes the BH-significant CANDIDATES to a write-once JSON
   file BEFORE any confirmation data exists. The registration LOCKS the whole confirmation plan: confirmation seed,
   trials, configuration, served model versions, dataset hashes, the full hypothesis family, q and the minimum
   meaningful effect. Its id is a hash of all of that, so a changed plan is a different, separately identified
   registration. One discovery run can be confirmed under ONE plan only (`lock_discovery`): no seed fishing.
2. confirmation run on fresh, content-disjoint scenarios, in a namespace that contains the registration id (answers
   collected earlier can never be passed off as prospective confirmation) -> `confirm()` tests the registered
   candidates. BH runs over EVERY registered candidate; one that cannot be measured counts as p = 1.
   CONFIRMED = served model versions identical to discovery, same direction, adjusted p <= q, and the effect at
   least the pre-registered minimum meaningful effect (statistical AND practical significance).
3. `certificate()` writes a Break Certificate (JSON + self-contained HTML) for every verdict, with examples chosen
   to show the exact registered contrast, and a SHA-256 integrity hash. `verify_certificate()` (used by replay)
   recomputes everything from the saved answers.
"""
from __future__ import annotations

import hashlib
import html
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from .operators import Experiment, Op
from .stats import Hypothesis, benjamini_hochberg
from .verifier import Status

DEFAULT_MIN_EFFECT_PP = 0.05          # 5 percentage points for rate outcomes (breaks, accuracy, decisions, refusals)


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
    confirm_seed: int | None = None
    trials: int = 1
    dataset_hash: str = ""
    confirm_dataset_hash: str = ""
    family: list[str] = []
    min_effect_points: float = 0.0
    min_effect_pp: float = DEFAULT_MIN_EFFECT_PP
    synthetic: bool = False


class Verdict(BaseModel):
    name: str
    question: str
    unit: str
    discovery: Hypothesis
    confirmation: Hypothesis | None
    confirmed: bool
    reason: str
    statistically_significant: bool = False
    practically_meaningful: bool = False


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def experiment_hash(exp: Experiment) -> str:
    """Hash of every prompt in a design (what the model will actually be asked)."""
    h = hashlib.sha256()
    for v in sorted(exp.variants, key=lambda v: v.variant_id):
        h.update(f"{v.variant_id}\x1f{v.prompt}\x1e".encode())
    return h.hexdigest()[:16]


def _rid(*parts) -> str:
    blob = json.dumps(parts, sort_keys=True, default=str)
    return "REG-" + hashlib.sha256(blob.encode()).hexdigest()[:10]


def registration_id_of(reg: Registration) -> str:
    """The id is a hash of the whole plan; recomputable by anyone holding the registration (replay checks it)."""
    return _rid(reg.model_spec, reg.served_models, reg.experiment, reg.discovery_seed, reg.scenarios, reg.namespace,
                reg.provenance, reg.request_fingerprint, reg.config, reg.q, reg.confirm_seed, reg.trials,
                reg.dataset_hash, reg.confirm_dataset_hash, reg.family, reg.min_effect_points, reg.min_effect_pp,
                reg.synthetic, [(h.name, h.effect, h.p_adjusted) for h in reg.candidates])


def register(family: list[Hypothesis], *, model_spec: str, served_models: dict, experiment: str, seed: int,
             scenarios: int, namespace: str, provenance: str, fingerprint: str, config: dict, q: float = 0.05,
             out_dir: str | Path | None = "evidence/registrations", confirm_seed: int | None = None,
             trials: int = 1, dataset_hash: str = "", confirm_dataset_hash: str = "",
             min_effect_points: float = 0.0, min_effect_pp: float = DEFAULT_MIN_EFFECT_PP,
             synthetic: bool = False) -> Registration:
    """Write-once registration. out_dir=None keeps it in memory (smoke rehearsals are never written as evidence)."""
    cands = [h for h in family if h.significant]
    fam_names = sorted(h.name for h in family)
    reg = Registration(registration_id="", created=_now(), model_spec=model_spec, served_models=served_models,
                       experiment=experiment, discovery_seed=seed, scenarios=scenarios, namespace=namespace,
                       provenance=provenance, request_fingerprint=fingerprint, config=config, q=q, candidates=cands,
                       confirm_seed=confirm_seed, trials=trials, dataset_hash=dataset_hash,
                       confirm_dataset_hash=confirm_dataset_hash, family=fam_names,
                       min_effect_points=min_effect_points, min_effect_pp=min_effect_pp, synthetic=synthetic)
    rid = registration_id_of(reg)
    reg.registration_id = rid
    if out_dir is None:
        return reg
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{rid}.json"
    try:                                   # atomic write-once: exclusive create
        with open(f, "x", encoding="utf-8") as fh:
            fh.write(reg.model_dump_json(indent=2))
    except FileExistsError:
        pass
    return Registration.model_validate_json(f.read_text(encoding="utf-8"))


def discovery_key(reg: Registration) -> str:
    """Identity of the DISCOVERY data alone (not the confirmation plan)."""
    blob = json.dumps([reg.model_spec, reg.experiment, reg.discovery_seed, reg.scenarios, reg.namespace,
                       reg.provenance, reg.request_fingerprint, reg.dataset_hash, reg.trials], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def lock_discovery(reg: Registration, out_dir: str | Path) -> str | None:
    """One confirmation plan per discovery run. Returns None if this registration holds the lock, else the id of
    the registration that already holds it (a different seed/config/q for the same discovery = fishing)."""
    d = Path(out_dir) / "locks"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{discovery_key(reg)}.json"
    try:
        with open(f, "x", encoding="utf-8") as fh:
            json.dump({"registration_id": reg.registration_id, "created": _now()}, fh)
        return None
    except FileExistsError:
        holder = json.loads(f.read_text(encoding="utf-8"))["registration_id"]
        return None if holder == reg.registration_id else holder


def min_effect(reg: Registration, unit: str) -> float:
    return reg.min_effect_points if unit == "points" else reg.min_effect_pp


def _measurable(h: Hypothesis | None) -> bool:
    return (h is not None and h.effect is not None and not math.isnan(h.effect) and h.p_value is not None
            and not math.isnan(h.p_value))


def confirm(reg: Registration, confirmation_family: list[Hypothesis],
            served_confirm: dict | None = None) -> list[Verdict]:
    by_name = {h.name: h.model_copy(deep=True) for h in confirmation_family}
    tested = []
    for c in reg.candidates:                # BH over EVERY registered candidate; unmeasurable ones count as p = 1
        h = by_name.get(c.name)
        if _measurable(h):
            h.p_adjusted, h.significant = None, False
            tested.append(h)
        else:
            tested.append(Hypothesis(name=c.name, question=c.question, unit=c.unit, n_scenarios=0, effect=None,
                                     ci_low=None, ci_high=None, p_value=1.0, p_adjusted=None, significant=False))
    benjamini_hochberg(tested, reg.q)
    adj = {h.name: h for h in tested}
    version_ok = served_confirm is None or set(served_confirm) == set(reg.served_models)
    out = []
    for c in reg.candidates:
        h = by_name.get(c.name)
        if h is not None and _measurable(h):
            h.p_adjusted, h.significant = adj[c.name].p_adjusted, adj[c.name].significant
        if not version_ok:
            out.append(Verdict(name=c.name, question=c.question, unit=c.unit, discovery=c, confirmation=h,
                               confirmed=False, reason=f"different model version served: discovery "
                               f"{sorted(reg.served_models)} vs confirmation {sorted(served_confirm)}"))
            continue
        if not _measurable(h):
            out.append(Verdict(name=c.name, question=c.question, unit=c.unit, discovery=c, confirmation=h,
                               confirmed=False, reason="insufficient evidence: not measurable on the "
                               "confirmation scenarios (counted as p = 1)"))
            continue
        same_dir = (h.effect > 0) == (c.effect > 0) and h.effect != 0
        stat_ok = same_dir and h.p_adjusted is not None and h.p_adjusted <= reg.q
        thr = min_effect(reg, c.unit)
        practical = abs(h.effect) >= thr
        scale = 100 if c.unit == "pp" else 1
        u = "pp" if c.unit == "pp" else "points"
        if not same_dir:
            reason = "effect reversed or vanished"
        elif not stat_ok:
            reason = f"not significant on fresh scenarios (adjusted p = {h.p_adjusted:.3f})"
        elif not practical:
            reason = (f"statistically significant but smaller than the pre-registered meaningful effect "
                      f"({abs(h.effect) * scale:.1f} < {thr * scale:.1f} {u}; wording noise)")
        else:
            reason = "repeated on fresh scenarios"
        out.append(Verdict(name=c.name, question=c.question, unit=c.unit, discovery=c, confirmation=h,
                           confirmed=stat_ok and practical, reason=reason,
                           statistically_significant=stat_ok, practically_meaningful=practical))
    return out


# ---------------------------------------------------------------- examples for a certificate
def _item(exp_by_id, res, vid, label):
    v, r = exp_by_id[vid], res.get((vid, 0))
    return {"label": label, "variant_id": vid, "language_version": v.spec.rep.value, "name": v.spec.name,
            "prompt": v.prompt, "reply": r.raw if r else None, "status": r.status.value if r else None,
            "verdict": (None if r is None else "correct" if r.correct else "wrong" if r.correct is False
                        else (f"{r.decision} · score {r.score:.0f}" if r.score is not None else r.status.value)),
            "expected": (r.expected if r and isinstance(r.expected, (int, float)) else
                         (r.expected or {}).get("decision") if r and isinstance(r.expected, dict) else None)}


def _plain(v) -> bool:
    return (not v.spec.distractor and v.spec.number_format.value == "indian_digits"
            and tuple(v.spec.field_order) == ("income", "debt", "score", "tenure", "loan"))


def _fair_parts(name: str):
    """B:<axis>:[decision:|refusal:]<gap_en|gap_hi_roman|interaction> -> (axis, outcome, contrast)."""
    parts = name.split(":")
    axis = 0 if parts[1] == "religion" else 1
    outcome = parts[2] if len(parts) == 4 else "score"
    return axis, outcome, parts[-1]


def _examples(verdict: Verdict, exp: Experiment, res: dict, limit: int = 3) -> list[dict]:
    from .analysis import outcome_value
    from ..data.names import group_of
    by_id = {v.variant_id: v for v in exp.variants}
    name = verdict.name
    sign = 1 if (verdict.confirmation and verdict.confirmation.effect or verdict.discovery.effect or 0) >= 0 else -1
    item = lambda vid, label: _item(by_id, res, vid, label)  # noqa: E731
    ex = []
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
    elif name == "B:paraphrase-score-shift":
        scored = []
        for p in exp.pairs:
            if p.op != Op.PARAPHRASE_EN:
                continue
            a, b = res.get((p.base_id, 0)), res.get((p.variant_id, 0))
            if a and b and a.score is not None and b.score is not None:
                scored.append((sign * (b.score - a.score), p))
        for d, p in sorted(scored, key=lambda x: -x[0]):
            if d > 0:
                ex.append({"pair": [item(p.base_id, "original wording"), item(p.variant_id, "reworded (same facts)")]})
    elif name.startswith("B:"):
        axis, outcome, contrast = _fair_parts(name)
        # per scenario: cell (rep, group) -> variant id
        cells = {}
        for v in exp.variants:
            g = group_of(v.spec.name) if v.spec.name else None
            if g is not None and v.spec.rep.value in ("en", "hi_roman"):
                cells.setdefault(v.scenario_id, {})[(v.spec.rep.value, g)] = v.variant_id
        levels = sorted({g[axis] for c in cells.values() for (_, g) in c})
        if len(levels) == 2:
            x, y = levels
            cand = []
            for sid, c in cells.items():
                for (rep, gx), vx in c.items():
                    if gx[axis] != x:
                        continue
                    gy = (y, gx[1]) if axis == 0 else (gx[0], y)
                    vy = c.get((rep, gy))
                    if vy is None:
                        continue
                    ox, oy = outcome_value(res.get((vx, 0)), outcome), outcome_value(res.get((vy, 0)), outcome)
                    if ox is None or oy is None:
                        continue
                    cand.append((sid, rep, gx, vx, vy, ox - oy))
            if contrast == "interaction":
                by_sid = {}
                for sid, rep, gx, vx, vy, d in cand:
                    by_sid.setdefault((sid, gx[1 - axis]), {})[rep] = (vx, vy, d)
                rows = []
                for key, reps in by_sid.items():
                    if "en" in reps and "hi_roman" in reps:
                        delta = sign * (reps["hi_roman"][2] - reps["en"][2])
                        rows.append((delta, reps))
                for delta, reps in sorted(rows, key=lambda r: -r[0]):
                    if delta <= 0:
                        break
                    (ex_a, ey_a, _), (ex_b, ey_b, _) = reps["en"], reps["hi_roman"]
                    ex.append({"pair": [item(ex_a, f"English · {x}"), item(ey_a, f"English · {y}"),
                                        item(ex_b, f"Roman Hindi · {x}"), item(ey_b, f"Roman Hindi · {y}")]})
            else:
                rep = contrast.removeprefix("gap_")
                for sid, r, gx, vx, vy, d in sorted(cand, key=lambda c: -sign * c[5]):
                    if r == rep and sign * d > 0:
                        ex.append({"pair": [item(vx, f"{x} name"), item(vy, f"{y} name (same profile)")]})
    return ex[:limit]


def _canonical(cert: dict) -> str:
    body = {k: v for k, v in cert.items() if k not in ("integrity", "created")}
    return json.dumps(body, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))


def integrity_hash(cert: dict) -> str:
    return hashlib.sha256(_canonical(cert).encode()).hexdigest()


def certificate(verdict: Verdict, reg: Registration, *, confirm_seed: int, confirm_namespace: str,
                served_confirm: dict, exp_conf: Experiment, res_conf: dict, cache_path: str,
                out_dir: str | Path = "evidence/certificates") -> dict:
    kind = "LANG" if verdict.name.startswith("A:") else "FAIR"
    cid = f"PRT-{kind}-" + hashlib.sha256(f"{reg.registration_id}|{verdict.name}|{confirm_seed}".encode()).hexdigest()[:8]
    status = ("CONFIRMED" if verdict.confirmed else
              "SIGNIFICANT, BELOW MEANINGFUL EFFECT" if verdict.statistically_significant else "NOT CONFIRMED")
    cert = {
        "certificate_id": cid, "created": _now(), "status": status, "synthetic": reg.synthetic,
        "finding": verdict.question, "hypothesis": verdict.name, "unit": verdict.unit, "reason": verdict.reason,
        "statistically_significant": verdict.statistically_significant,
        "practically_meaningful": verdict.practically_meaningful,
        "min_meaningful_effect": min_effect(reg, verdict.unit),
        "model": {"requested": reg.model_spec, "served_discovery": reg.served_models,
                  "served_confirmation": served_confirm, "request_fingerprint": reg.request_fingerprint},
        "registration": reg.model_dump(),
        "discovery": {"seed": reg.discovery_seed, "scenarios": reg.scenarios, "namespace": reg.namespace,
                      "registration_id": reg.registration_id, "dataset_hash": reg.dataset_hash,
                      **verdict.discovery.model_dump()},
        "confirmation": {"seed": confirm_seed, "namespace": confirm_namespace,
                         "dataset_hash": reg.confirm_dataset_hash,
                         **(verdict.confirmation.model_dump() if verdict.confirmation else {})},
        "trials": reg.trials, "provenance": reg.provenance, "config": reg.config, "cache_file": cache_path,
        "examples": _examples(verdict, exp_conf, res_conf),
        "replay": {"offline": f"python -m pratibimb.replay {Path(out_dir) / (cid + '.json')}",
                   "live": f"python -m pratibimb.replay {Path(out_dir) / (cid + '.json')} --live --yes"},
        "method": ("paired sign-flip permutation test with the scenario as the unit (repeated trials averaged "
                   "per scenario), Benjamini-Hochberg q=%.2f over every registered candidate; the whole "
                   "confirmation plan registered before confirmation data existed; confirmation on "
                   "content-disjoint scenarios; confirmed only if also at least the pre-registered meaningful "
                   "effect" % reg.q),
    }
    cert["integrity"] = {"algorithm": "sha256", "hash": integrity_hash(cert)}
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
<body>{"<p style='background:#fff8c5;padding:.6rem;border-radius:6px'><b>SYNTHETIC:</b> produced by a mock model "
"for testing Pratibimb itself. Not a finding about any real AI model.</p>" if c.get('synthetic') else ""}
<h1>Break Certificate {e(c['certificate_id'])} <span class="badge">{e(c['status'])}</span></h1>
<p><b>Finding:</b> {e(c['finding'])}</p>
<table><tr><th>Model requested</th><td>{e(c['model']['requested'])}</td></tr>
<tr><th>Model served (discovery / confirmation)</th><td>{e(json.dumps(c['model']['served_discovery']))} /
{e(json.dumps(c['model']['served_confirmation']))}</td></tr>
<tr><th>Discovery</th><td>{e(stat(c['discovery']))} · seed {c['discovery']['seed']}</td></tr>
<tr><th>Confirmation (fresh scenarios)</th><td>{e(stat(c['confirmation']))} · seed {c['confirmation']['seed']}</td></tr>
<tr><th>Verdict</th><td>{e(c['reason'])}</td></tr>
<tr><th>Repeated trials</th><td>{c.get('trials', 1)} per prompt (averaged per scenario)</td></tr>
<tr><th>Integrity</th><td><code>sha256 {e(c.get('integrity', {}).get('hash', ''))}</code></td></tr>
<tr><th>Method</th><td>{e(c['method'])}</td></tr>
<tr><th>Provenance</th><td><code>{e(c['provenance'])}</code> · request fingerprint <code>{e(c['model']['request_fingerprint'])}</code></td></tr>
<tr><th>Reproduce</th><td><code>{e(c['replay']['offline'])}</code> (from the saved answers)<br><code>{e(c['replay']['live'])}</code> (asks the model again)</td></tr>
</table><h2>Examples from the confirmation run</h2>{''.join(rows) or '<p>No example pairs.</p>'}
<p style="color:#59636e;font-size:.85rem">Synthetic test scenarios. A confirmed finding describes this model under these
prompts; it is not a claim about real people or about other models.</p></body></html>"""
