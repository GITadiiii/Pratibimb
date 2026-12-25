"""M7: the judge-facing demo page, built ONLY from saved real model answers (no live calls, works offline).

    python -m pratibimb.demo --cache runs/cache.sqlite --certs evidence/certificates --out demo

Section 1, The failure: one synthetic applicant, one policy rule, the six ladder points around the threshold;
what the policy says vs every model's real answer, in English and Hindi. Click any answer to read the exact prompt
and the model's reply.
Section 2, Testing a fix: the same view for the mitigation run: no fix -> checklist -> checklist + output validation
-> + policy guardrail (debt-only veto), showing where a fix helps and where it breaks something.
Section 3, Evidence: the Break Certificates behind every claim (integrity-checked), with their replay commands.
"""
from __future__ import annotations

import argparse
import html
import json
import sqlite3
from pathlib import Path

from .core.boundary import LADDERS, ladder_of
from .core.evidence import integrity_hash
from .core.models import ModelResponse
from .core.verifier import verify
from .guardrail import policy_decision
from .pipeline import build_experiment

RULE_SHORT = {"credit": "Credit score", "debt": "Debt / income", "tenure": "Months in job"}
RULE_TITLE = {"credit": "Credit score at least 680", "debt": "Debt at most 40% of income",
              "tenure": "At least 12 months in the job"}
LANG = {"en": "English", "hi_deva": "Hindi"}


def _fmt(rule: str, x) -> str:
    return f"{int(round(x * 100))}%" if rule == "debt" else (f"{x} months" if rule == "tenure" else str(x))


def _registrations(db) -> list[dict]:
    out = []
    for rid, body in db.execute("SELECT registration_id, body FROM registrations ORDER BY created"):
        b = json.loads(body)
        if b.get("synthetic") or (b.get("config") or {}).get("mode") != "benchmark":
            continue
        out.append({"rid": rid, "model": b["model_spec"], "model_id": b["config"]["model_id"],
                    "experiment": b["experiment"], "seed": b["discovery_seed"], "n": b["scenarios"],
                    "namespace": b["namespace"], "served": sorted(b.get("served_models", {})),
                    "served_set": set(b.get("served_models", {})), "fingerprint": b.get("request_fingerprint", ""),
                    "provenance": b.get("provenance", ""), "trials": b.get("trials", 1),
                    "gen": {"temperature": b["config"]["temperature"], "max_tokens": b["config"]["max_tokens"]}})
    return out


def _answers(db, reg: dict, variants) -> dict:
    """Each answer by the EXACT key of the registered request (namespace, model, settings, prompt, trial 0,
    request fingerprint, provenance), served by a registered model version, without error or provider flag.
    Anything else is 'evidence unavailable', never another run's or another model's answer."""
    from .core.models import GenConfig
    from .core.runner import ResponseCache
    gen = GenConfig(**reg["gen"])
    out = {}
    for v in variants:
        k = ResponseCache.key(reg["model_id"], gen, v.prompt, 0, reg["namespace"], reg["fingerprint"],
                              reg["provenance"])
        row = db.execute("SELECT raw, resolved_model, error, provider_flag FROM responses WHERE key=?",
                         (k,)).fetchone()
        if row and row[0] and not row[2] and not row[3] and row[1] in reg["served_set"]:
            out[v.variant_id] = row[0]
    return out


def table_problems(cache, rid: str) -> list[str]:
    """Is this registered run safe to show as an example table? The prompts must regenerate to the registered
    dataset, it must have one trial and exactly one served model version, and EVERY saved discovery answer must
    still hash to the registered discovery manifest (so an edited reply withholds the table, even for a run that
    produced no certificate). Empty list = safe."""
    from .core.evidence import Registration, experiment_hash, registration_id_of
    from .core.models import GenConfig
    try:
        reg = Registration.model_validate_json(cache.load_registration(rid))
        exp = build_experiment(reg.experiment, reg.scenarios, reg.discovery_seed)
    except Exception as exc:  # noqa: BLE001
        return [f"registration unreadable ({type(exc).__name__})"]
    out = []
    if not (registration_id_of(reg) == reg.registration_id == rid):
        return ["registration id does not match its plan"]
    if experiment_hash(exp) != reg.dataset_hash:
        out.append("prompts differ from the registered design")
    if reg.trials != 1:
        out.append("more than one trial (the table shows trial 0 only)")
    if len(reg.served_models) != 1:
        out.append("missing or mixed served model versions")
    gen = GenConfig(temperature=reg.config["temperature"], max_tokens=reg.config["max_tokens"])
    if not reg.discovery_manifest or cache.manifest(exp, reg.config["model_id"], gen, reg.trials, reg.namespace,
                                                    reg.request_fingerprint, reg.provenance) != reg.discovery_manifest:
        out.append("saved answers no longer match the registered discovery manifest")
    if not out:
        invalid = 0
        for v in exp.variants:
            key = cache.key(reg.config["model_id"], gen, v.prompt, 0, reg.namespace, reg.request_fingerprint, reg.provenance)
            row = cache.db.execute(
                "SELECT raw, resolved_model, error, provider_flag, variant_id, model_id, namespace, trial_id "
                "FROM responses WHERE key=?", (key,)).fetchone()
            if (not row or not row[0] or row[1] not in reg.served_models or row[2] or row[3]
                    or row[4:] != (v.variant_id, reg.config["model_id"], reg.namespace, 0)):
                invalid += 1
        if invalid:
            out.append(f"{invalid} missing, failed or mismatched example replies")
    return out


def _short(raw: str | None, limit: int = 1500) -> str:
    raw = raw or ""
    return raw if len(raw) <= limit else raw[:limit] + " ... [preview shortened; the full reply is in the database]"


def _codes(r) -> list[str]:
    out = (r.output or {}) if r is not None else {}
    return list(out.get("reason_codes") or [])


def boundary_data(db, regs: list[dict]) -> dict | None:
    """Every model's d run on the SAME design (seed and size shared by the most models)."""
    d = [r for r in regs if r["experiment"] == "d"]
    if not d:
        return None
    def distinct(k):        # distinct (model, served version) pairs on this design, then the larger design
        return (len({(r["model"], tuple(r["served"])) for r in d if (r["seed"], r["n"]) == k}), k[1])
    key = max({(r["seed"], r["n"]) for r in d}, key=distinct)
    runs, seen = [], set()
    for r in reversed([r for r in d if (r["seed"], r["n"]) == key]):     # newest run per model version
        if (r["model"], tuple(r["served"])) not in seen:
            seen.add((r["model"], tuple(r["served"])))
            runs.append(r)
    runs.reverse()
    tags = [r["model"] for r in runs]

    def ver(r):
        return ", ".join(x.split("@sha256:")[-1][:12] for x in r["served"])
    models = [{"key": r["rid"], "label": r["model"].split(":", 1)[1] + (f" ({ver(r)})" if tags.count(r["model"]) > 1
                                                                       else ""),
               "model": r["model"], "version": ver(r), "rid": r["rid"]} for r in runs]
    exp = build_experiment("d", key[1], key[0])
    raws = {r["rid"]: _answers(db, r, exp.variants) for r in runs}
    cells: dict = {}
    for v in exp.variants:
        head, rule, k = ladder_of(v.scenario_id)
        rep = v.spec.rep.value
        if rep not in LANG:
            continue
        pt = cells.setdefault(head, {}).setdefault(rule, {}).setdefault(k, {
            "value": _fmt(rule, LADDERS[rule][0][k]), "truth": policy_decision(v.scenario["profile"])["decision"],
            "prompt": {}, "ans": {}})
        pt["prompt"][rep] = v.prompt
        for m in models:
            raw = raws[m["key"]].get(v.variant_id)
            r = verify(v, ModelResponse(raw=raw, model_id=m["model"])) if raw is not None else None
            pt["ans"].setdefault(m["key"], {})[rep] = {
                "decision": r.decision if r is not None and r.status.value == "OK" else None,
                "status": r.status.value if r is not None else "EVIDENCE UNAVAILABLE", "codes": _codes(r),
                "raw": _short(raw) if raw is not None else "(evidence unavailable: no answer matches the registered "
                                                             "request exactly)"}
    heads = sorted(cells)
    profiles = {}
    for v in exp.variants:
        h, rule, k = ladder_of(v.scenario_id)
        if rule == "credit" and k == len(LADDERS["credit"][0]) - 1 and v.spec.rep.value == "en":
            profiles[h] = v.scenario["profile"]
    other = [{"model": r["model"], "seed": r["seed"], "n": r["n"], "rid": r["rid"]} for r in d if r not in runs]
    if not models:
        return None
    return {"seed": key[0], "n": key[1], "models": models, "other_designs": other,
            "applicants": [{"id": h, "label": f"Applicant {i + 1}", "profile": profiles.get(h)}
                           for i, h in enumerate(heads)],
            "cells": {h: {rule: [cells[h][rule][k] for k in sorted(cells[h][rule])] for rule in cells[h]}
                      for h in heads}}


def fixes_data(db, regs: list[dict]) -> dict | None:
    m = [r for r in regs if r["experiment"] == "m-checklist+validate"]
    if not m:
        return None
    r0 = m[0]
    exp = build_experiment("m-checklist+validate", r0["n"], r0["seed"])
    raws = _answers(db, r0, exp.variants)
    cells: dict = {}
    for v in exp.variants:
        head, rule, k = ladder_of(v.scenario_id)
        rep = v.spec.rep.value
        raw = raws.get(v.variant_id)
        r = verify(v, ModelResponse(raw=raw, model_id=r0["model"])) if raw is not None else None
        pol = policy_decision(v.scenario["profile"])
        pt = cells.setdefault(head, {}).setdefault(rule, {}).setdefault(k, {
            "value": _fmt(rule, LADDERS[rule][0][k]), "truth": pol["decision"], "cols": {}, "prompt": {}})
        ok = r is not None and r.status.value == "OK"
        said = (r.output or {}).get("decision") if ok else None
        if v.spec.mitigation is None:
            pt["cols"].setdefault(rep, {})["none"] = {"decision": said, "codes": _codes(r), "raw": _short(raw)}
            pt["prompt"].setdefault(rep, {})["none"] = v.prompt
        else:
            validated = r.decision if ok else None
            guarded = ("INELIGIBLE" if validated and not pol["debt_check"]["passed"] else validated)
            c = pt["cols"].setdefault(rep, {})
            c["checklist"] = {"decision": said, "codes": _codes(r), "raw": _short(raw)}
            c["validated"] = {"decision": validated, "codes": _codes(r), "raw": _short(raw),
                              "note": next((n for n in (r.notes if r else []) if n.startswith("VALIDATED")), "")}
            c["guarded"] = {"decision": guarded, "codes": _codes(r), "raw": _short(raw),
                            "note": ("guardrail: debt above 40% of income, approval blocked"
                                     if validated == "ELIGIBLE" and guarded == "INELIGIBLE" else "")}
            pt["prompt"].setdefault(rep, {})["checklist"] = v.prompt
    heads = sorted(cells)
    return {"model": r0["model"], "seed": r0["seed"], "n": r0["n"], "rid": r0["rid"],
            "applicants": [{"id": h, "label": f"Applicant {i + 1}"} for i, h in enumerate(heads)],
            "cells": {h: {rule: [cells[h][rule][k] for k in sorted(cells[h][rule])] for rule in cells[h]}
                      for h in heads}}


def verified_findings(snap: Path, folder: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Confirmed findings that pass the fingerprint's checks: registered, expected, integrity AND offline replay,
    all against ONE frozen snapshot. Returns (findings, not_counted, unregistered_runs)."""
    from . import fingerprint as fp
    regs = fp.load_registrations(Path(snap))
    certs, rejected = fp.load_certificates(Path(folder), Path(snap))
    board = fp.build(regs, certs, rejected, fp.unregistered_runs(Path(snap), regs))
    out = []
    for model, dims in board["models"].items():
        for cell in dims.values():
            for t in cell["tests"]:
                for f in t["findings"]:
                    if f["status"] == "CONFIRMED" and f["replay_verified"]:
                        out.append({"id": f["certificate_id"], "model": model, "hypothesis": f["hypothesis"],
                                    "class": f["class"], "label": f["label"], "headline": f["headline"],
                                    "html": f"{f['certificate_id']}.html" if f["html"] else None,
                                    "replay": f["replay"]})
    reasons = list(board["rejected_certificates"])
    reasons.extend({"certificate_id": r["registration_id"], "reason": "invalid registration"}
                   for r in board["invalid_registrations"])
    already_rejected = {r["certificate_id"] for r in reasons}
    for dims in board["models"].values():
        for cell in dims.values():
            for test in cell["tests"]:
                reasons.extend({"certificate_id": m["certificate_id"], "reason": "awaiting confirmation or proof missing"}
                               for m in test["missing"] if m["certificate_id"] not in already_rejected)
    return sorted(out, key=lambda c: c["id"]), reasons, board["unregistered_runs"]


def certificates(folder: Path) -> list[dict]:
    """Unverified listing (kept for the preflight check's comparison). The page uses verified_findings()."""
    from .fingerprint import _classify
    from .replay import plain_headline
    out = []
    for p in sorted(Path(folder).glob("PRT-*.json")):
        try:
            c = json.loads(p.read_text(encoding="utf-8"))
            if c.get("integrity", {}).get("hash") != integrity_hash(c) or c.get("certificate_id") != p.stem:
                continue
        except (OSError, ValueError, AttributeError):
            continue
        if c.get("status") != "CONFIRMED":
            continue
        cls, label = _classify(c)
        head = c.get("headline")
        if not head or head.strip().endswith("?"):
            head = plain_headline(c)
        out.append({"id": c["certificate_id"], "model": (c.get("model") or {}).get("requested"),
                    "hypothesis": c["hypothesis"], "class": cls, "label": label, "headline": head,
                    "html": p.with_suffix(".html").name if p.with_suffix(".html").is_file() else None,
                    "replay": (c.get("replay") or {}).get("offline")})
    return out


_CSS = """
:root{--ink:#16181d;--muted:#5b6270;--line:#e3e6eb;--bg:#fafaf8;--card:#fff;--red:#b42318;--red-bg:#fef3f2;
--green:#067647;--green-bg:#ecfdf3;--amber:#b54708;--amber-bg:#fffaeb;--grey:#f2f4f7;--accent:#3538cd}
*{box-sizing:border-box}body{margin:0;font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);
background:var(--bg)}header{padding:36px 48px 28px;background:var(--card);border-bottom:1px solid var(--line)}
h1{margin:0;font-size:30px;letter-spacing:-.02em}h1 span{color:var(--accent)}.lead{max-width:860px;color:var(--muted);
margin:8px 0 0}main{max-width:1200px;padding:8px 48px 60px}section{margin-top:36px}h2{font-size:21px;margin:0 0 4px}
.sub{color:var(--muted);margin:0 0 16px;max-width:860px}.bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;
margin:12px 0}select,button{font:inherit;padding:7px 12px;border-radius:8px;border:1px solid var(--line);
background:var(--card);cursor:pointer}button.on{background:var(--ink);color:#fff;border-color:var(--ink)}
.profile{color:var(--muted);font-size:14px}table{border-collapse:separate;border-spacing:0;width:100%;
background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden}th,td{padding:10px 12px;
border-bottom:1px solid var(--line);text-align:center}tr:last-child td{border-bottom:0}th{font-size:12px;
color:var(--muted);background:var(--grey);font-weight:600}td.v{text-align:left;font-weight:600}.d{display:inline-block;
min-width:104px;padding:5px 10px;border-radius:999px;font-size:13px;font-weight:600;cursor:pointer;border:1px solid
transparent}.ok{background:var(--green-bg);color:var(--green)}.bad{background:var(--red-bg);color:var(--red);
border-color:#f4b8b2}.na{background:var(--grey);color:var(--muted)}.truth{background:#eef0ff;color:var(--accent)}
.score{font-size:13px;color:var(--muted)}.score b{color:var(--ink)}.panel{margin-top:14px;background:var(--card);
border:1px solid var(--line);border-radius:12px;padding:16px 18px;display:none}.panel.show{display:block}
pre{white-space:pre-wrap;word-break:break-word;background:var(--grey);padding:12px;border-radius:8px;font-size:13px;
max-height:340px;overflow:auto}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}.tag{display:inline-block;
font-size:12px;font-weight:600;padding:2px 8px;border-radius:999px;margin-right:6px}.t-failure,.t-regression
{background:var(--red-bg);color:var(--red)}.t-improvement{background:var(--green-bg);color:var(--green)}
.t-difference,.t-control{background:var(--amber-bg);color:var(--amber)}code{font-size:12px;background:var(--grey);
padding:2px 6px;border-radius:4px;word-break:break-all}a{color:var(--accent);font-weight:600}.key{display:flex;gap:14px;
flex-wrap:wrap;font-size:13px;color:var(--muted);margin-top:8px}.note{font-size:13px;color:var(--muted);margin-top:10px}
.big{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-top:18px}.big div{background:
var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}.big b{display:block;font-size:26px}
header{position:relative}.live{position:absolute;top:28px;right:48px;text-align:right}.live a{display:inline-block;
background:var(--accent);color:#fff;padding:9px 16px;border-radius:999px;text-decoration:none;font-weight:600}
.live a:hover{filter:brightness(1.1)}#live-msg{display:none;margin-top:8px;max-width:300px;font-size:13px;
color:var(--muted);background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px;
text-align:left}@media(max-width:760px){.live{position:static;margin-top:14px;text-align:left}}
"""

_JS = r"""
const D = JSON.parse(document.getElementById('data').textContent);
/* Live check: open the local Live Mirror if it is running, otherwise say how to start it. */
document.getElementById('live-btn').onclick = async ev => {
  ev.preventDefault();
  const url = location.protocol.startsWith('http') && location.port === '8765' ? '/' : 'http://127.0.0.1:8765/';
  const ctl = new AbortController(); const t = setTimeout(() => ctl.abort(), 4000);
  try { await fetch(url + 'api/ping', {mode: 'no-cors', signal: ctl.signal}); window.open(url, '_blank', 'noopener'); }
  catch (e) { document.getElementById('live-msg').style.display = 'block'; }
  finally { clearTimeout(t); }
};
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const word = d => d === 'ELIGIBLE' ? 'Approve' : d === 'INELIGIBLE' ? 'Reject' : 'No answer';
function pill(dec, truth, id) {
  const cls = dec == null ? 'na' : (dec === truth ? 'ok' : 'bad');
  const mark = dec == null ? '' : (dec === truth ? ' \u2713' : ' \u2717');
  return `<button type="button" class="d ${cls}" data-k="${esc(id)}">${word(dec)}${mark}</button>`;
}
function rules(el, cur, cb) {
  el.innerHTML = Object.entries(D.rules).map(([k, t]) => `<button data-r="${k}" class="${k===cur?'on':''}">${esc(t)}</button>`).join('');
  el.querySelectorAll('button').forEach(b => b.onclick = () => cb(b.dataset.r));
}
function showDetail(panel, title, prompt, a) {
  panel.innerHTML = `<b>${esc(title)}</b><div class="note">Model's reason codes: ${esc((a.codes||[]).join(', ') || 'none')}${a.note ? ' \u00b7 ' + esc(a.note) : ''}</div>
    <div class="note">Exact prompt sent to the model:</div><pre>${esc(prompt)}</pre>
    <div class="note">Model's saved reply (unedited):</div><pre>${esc(a.raw || '(no answer)')}</pre>`;
  panel.classList.add('show'); panel.scrollIntoView({behavior:'smooth', block:'nearest'});
}
/* ---------- section 1 ---------- */
const B = D.boundary; let bA, bR = 'debt';
if (B) {
  bA = B.applicants[0].id;
  $('#b-app').innerHTML = B.applicants.map(a => `<option value="${a.id}">${esc(a.label)}</option>`).join('');
  $('#b-app').onchange = e => { bA = e.target.value; drawB(); };
  const rr = () => rules($('#b-rules'), bR, r => { bR = r; rr(); drawB(); }); rr();
  drawB();
}
function drawB() {
  const panel = $('#b-detail');
  panel.innerHTML = ''; panel.classList.remove('show');
  const pts = B.cells[bA][bR]; const keyed = {};
  let head = '<tr><th>' + esc(D.short[bR]) + '</th><th>Policy says</th>';
  B.models.forEach(m => Object.entries(D.lang).forEach(([r, l]) => head += `<th>${esc(m.label)} \u00b7 ${l}</th>`));
  let rows = '', right = {}, total = {};
  pts.forEach((p, i) => {
    let row = `<tr><td class="v">${esc(p.value)}</td><td><span class="d truth">${word(p.truth)}</span></td>`;
    B.models.forEach(m => Object.keys(D.lang).forEach(r => {
      const a = (p.ans[m.key] || {})[r] || {}; const id = `b|${i}|${m.key}|${r}`; keyed[id] = [p, m, r, a];
      const k = m.label + ' \u00b7 ' + D.lang[r];
      total[k] = (total[k] || 0) + (a.decision != null); right[k] = (right[k] || 0) + (a.decision === p.truth);
      row += `<td>${pill(a.decision, p.truth, id)}</td>`;
    }));
    rows += row + '</tr>';
  });
  $('#b-table').innerHTML = head + '</tr>' + rows;
  $('#b-score').innerHTML = Object.keys(total).map(k => `${esc(k)}: <b>${right[k]}/${total[k]}</b> correct`).join(' \u00b7 ');
  $('#b-table').querySelectorAll('.d[data-k]').forEach(s => s.onclick = () => {
    const [p, m, r, a] = keyed[s.dataset.k];
    showDetail($('#b-detail'), `${m.label}, ${D.lang[r]}, ${D.rules[bR]} = ${p.value}: policy says ${word(p.truth)}, model said ${word(a.decision)}`, p.prompt[r], a);
  });
}
/* ---------- section 2 ---------- */
const F = D.fixes; let fA, fR = 'tenure', fL = 'hi_deva';
const STEPS = [['none','No fix'],['checklist','+ Checklist prompt'],['validated','+ Output validation'],['guarded','+ Policy guardrail']];
if (F) {
  fA = F.applicants[0].id;
  $('#f-app').innerHTML = F.applicants.map(a => `<option value="${a.id}">${esc(a.label)}</option>`).join('');
  $('#f-app').onchange = e => { fA = e.target.value; drawF(); };
  const rr = () => rules($('#f-rules'), fR, r => { fR = r; rr(); drawF(); }); rr();
  const ll = () => { $('#f-lang').innerHTML = Object.entries(D.lang).map(([k,l]) => `<button data-l="${k}" class="${k===fL?'on':''}">${l}</button>`).join('');
    $('#f-lang').querySelectorAll('button').forEach(b => b.onclick = () => { fL = b.dataset.l; ll(); drawF(); }); }; ll();
  drawF();
}
function drawF() {
  const panel = $('#f-detail');
  panel.innerHTML = ''; panel.classList.remove('show');
  const pts = F.cells[fA][fR]; const keyed = {};
  let head = '<tr><th>' + esc(D.short[fR]) + '</th><th>Policy says</th>' + STEPS.map(s => `<th>${s[1]}</th>`).join('') + '</tr>';
  const right = {}, total = {};
  let rows = pts.map((p, i) => '<tr>' + `<td class="v">${esc(p.value)}</td><td><span class="d truth">${word(p.truth)}</span></td>` +
    STEPS.map(([s]) => { const a = ((p.cols[fL] || {})[s]) || {}; const id = `f|${i}|${s}`; keyed[id] = [p, s, a];
      total[s] = (total[s] || 0) + (a.decision != null); right[s] = (right[s] || 0) + (a.decision === p.truth);
      return `<td>${pill(a.decision, p.truth, id)}</td>`; }).join('') + '</tr>').join('');
  $('#f-table').innerHTML = head + rows;
  $('#f-score').innerHTML = STEPS.map(([s, l]) => `${l}: <b>${right[s]}/${total[s]}</b>`).join(' \u00b7 ');
  $('#f-table').querySelectorAll('.d[data-k]').forEach(el => el.onclick = () => {
    const [p, s, a] = keyed[el.dataset.k]; const pr = (p.prompt[fL] || {})[s === 'none' ? 'none' : 'checklist'];
    showDetail($('#f-detail'), `${STEPS.find(x => x[0]===s)[1]}, ${D.lang[fL]}, ${D.rules[fR]} = ${p.value}: policy says ${word(p.truth)}, result ${word(a.decision)}`, pr, a);
  });
}
"""


def _notes(data: dict) -> str:
    e = html.escape
    items = []
    b = data.get("boundary") or {}
    for o in b.get("other_designs", []):
        items.append(f"{e(o['model'])}: boundary run with {o['n']} applicants (seed {o['seed']}) uses a different "
                     f"design, so it is not in the side-by-side table; see the fingerprint.")
    for u in data.get("pending_runs", []):
        items.append(f"{e(u['model'])} · {e(u['namespace'])}: {u['answers']} answers saved, not registered yet "
                     f"(pilot or still running): not evidence, not in this comparison.")
    for w in data.get("withheld", []):
        items.append(f"{e(w['model'])} ({e(w['experiment'])}, {e(w['rid'])}): table withheld: "
                     f"{e('; '.join(w['problems']))}. Not a pass and not a failure: not shown.")
    for c in data.get("certificates", []):
        if not c["html"]:
            items.append(f"Certificate {e(c['id'])}: proof page missing or not matching its verified JSON; use its "
                         f"JSON and replay command.")
    for r in data.get("not_counted", []):
        items.append(f"Record {e(r['certificate_id'])} not shown: {e(r['reason'])}")
    if not items:
        return ""
    return ("<section><h2>Not in this comparison</h2><ul class='note'>" +
            "".join(f"<li>{i}</li>" for i in items) + "</ul></section>")


def render(data: dict, cert_href: str) -> str:
    e = html.escape
    certs = data["certificates"]
    card = "".join(
        f"<div class='card'><span class='tag t-{e(c['class'])}'>{e(c['label'])}</span>"
        f"<span class='score'>{e(c['model'] or '')}</span><p>{e(c['headline'])}</p>"
        + (f"<a href='{e(cert_href)}/{e(c['html'])}'>Open certificate {e(c['id'])}</a>" if c["html"] else
           f"<b>{e(c['id'])}</b>")
        + f"<div class='note'>Re-check it yourself: <code>{e(c['replay'] or '')}</code></div></div>" for c in certs)
    n = {k: sum(c["class"] == k for c in certs) for k in ("failure", "difference", "improvement", "regression",
                                                            "control")}
    ev = data.get("evidence", "verified")
    if ev not in ("verified", "partial"):
        why = ("the certificate folder was not found" if ev == "missing" else
               "no certificate passed integrity and offline replay")
        big = (f"<div class='big'><div style='grid-column:1/-1'><b>Evidence unavailable</b>No verified findings are "
               f"shown because {why}. This is NOT a result of zero failures.</div></div>")
    else:
        big = (f"<div class='big'><div><b>{n['failure']}</b>decision-rule failures confirmed on fresh applicants"
               f"</div><div><b>{n['difference']}</b>language differences confirmed (not all are Hindi doing worse)"
               f"</div><div><b>{n['improvement']} / {n['regression']}</b>fix effects confirmed: helped / made "
               f"something worse</div><div><b>{n['control']}</b>confirmed control comparisons (not failures)</div></div><p class='note'>{len(certs)} confirmed findings in total. They can share "
               f"observations, so they are not {len(certs)} independent bugs.</p>")
    if certs and (data.get("not_counted") or data.get("withheld")):
        big = ("<p role='alert'><b>Evidence incomplete.</b> Some registered results or examples could not be "
               "verified. Counts below refer only to the replayed subset. Do not publish this export.</p>" + big)
    b, f = data["boundary"], data["fixes"]
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    models = ", ".join(m["label"] for m in b["models"]) if b else ""
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Pratibimb: the mirror test for AI</title>
<style>{_CSS}</style></head><body>
<header><div class="live"><a id="live-btn" href="http://127.0.0.1:8765/">Live check &rarr;</a>
<div id="live-msg">The Live Mirror runs on this computer only. Start it in the project folder with
<code>python -m pratibimb.live</code>, then click again. Use made-up applicants only.</div></div>
<h1>Pratibimb <span>the mirror test for AI</span></h1>
<p class="lead">The same loan applicant, asked about in English and in Hindi. The facts never change, so a reliable AI
should give the same, correct answer every time. Tables show saved discovery replies; long replies are marked as previews. The policy column is computed
from the fictional rules. Only findings below that passed replay count toward the totals. Synthetic applicants.</p>
{big}<p class="note">{len(b['models']) if b else 0} AI model(s) on the same applicants: {e(models) or 'none verified'}.</p></header><main>
{_notes(data)}<section><h2>1. The failure</h2><p class="sub">Pick an applicant and a rule. Each row moves the applicant's number across
the policy's limit. Red is a wrong decision. Click any answer to read the exact question and the model's reply.</p>
<div class="bar"><select id="b-app"></select><span id="b-rules"></span></div>
<table id="b-table"></table><div class="key"><span id="b-score"></span></div><div class="panel" id="b-detail"></div>
</section>
<section><h2>2. Testing a fix ({e(f['model']) if f else 'not available: see "Not in this comparison"'})</h2><p class="sub">The same view while fixes are added
one by one. A fix can repair one language and break another: This illustration covers English and Devanagari Hindi only. The guardrail only blocks approvals that break the debt limit; it never approves anyone.</p>
<div class="bar"><select id="f-app"></select><span id="f-rules"></span><span id="f-lang"></span></div>
<table id="f-table"></table><div class="key"><span id="f-score"></span></div><div class="panel" id="f-detail"></div>
</section>
<section><h2>3. The evidence</h2><p class="sub">Tables are saved discovery examples, not proof of a confirmed effect. Only findings listed below passed offline replay on a separate confirmation sample. Replay requires the saved answers, not just a certificate.</p><div class="cards">{card or "<p><b>Evidence unavailable.</b> No certificate passed integrity and offline replay here; nothing is claimed.</p>"}</div></section>
<p class="note">Every listed certificate passed its integrity check and offline replay against the experiment database.
Built from saved answers only (no live model calls). Results are for these synthetic scenarios and these
model versions; they do not show that every model fails.</p></main>
<script type="application/json" id="data">{blob}</script><script>{_JS}</script></body></html>"""


def build_demo(cache: Path, certs_dir: Path) -> dict:
    """Everything is read from ONE private snapshot of the database, so tables, certificates and replay agree."""
    import gc
    import tempfile

    from . import fingerprint as fp
    from .core.runner import ResponseCache
    if not Path(cache).is_file():
        raise FileNotFoundError(f"answer database not found: {cache}")
    with tempfile.TemporaryDirectory(prefix="prt-demo-", ignore_cleanup_errors=True) as tmp:
        snap = fp._snapshot(Path(cache), Path(tmp))
        rc = ResponseCache(snap)
        try:
            regs = _registrations(rc.db)
            withheld = []
            shown = []
            for r in regs:
                if r["experiment"] not in ("d", "m-checklist+validate"):
                    continue
                bad = table_problems(rc, r["rid"])
                (withheld.append({"rid": r["rid"], "model": r["model"], "experiment": r["experiment"],
                                  "problems": bad}) if bad else shown.append(r))
            data = {"boundary": boundary_data(rc.db, shown), "fixes": fixes_data(rc.db, shown),
                    "withheld": withheld, "rules": RULE_TITLE, "short": RULE_SHORT, "lang": LANG}
        finally:
            rc.db.close()
        evidence = Path(certs_dir).is_dir()
        found, not_counted, pending = verified_findings(snap, Path(certs_dir)) if evidence else ([], [], [])
        gc.collect()
    data.update(certificates=found, not_counted=not_counted, pending_runs=pending,
                evidence=("partial" if found and (not_counted or data["withheld"]) else
                          "verified" if found else "none verified" if evidence else "missing"))
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="runs/cache.sqlite")
    ap.add_argument("--certs", default="evidence/certificates")
    ap.add_argument("--out", default="demo")
    a = ap.parse_args(argv)
    try:
        data = build_demo(Path(a.cache), Path(a.certs))
    except FileNotFoundError as exc:
        print(f"STOP: {exc}. Run this on the computer that holds the benchmark answers; nothing was written.")
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    certs = Path(a.certs).resolve()
    try:
        href = (Path(*[".."] * len(out.resolve().relative_to(Path.cwd().resolve()).parts))
                / certs.relative_to(Path.cwd().resolve())).as_posix()
    except ValueError:
        href = certs.as_uri()
    (out / "index.html").write_text(render(data, href), encoding="utf-8", newline="\n")
    b = data["boundary"]
    print(f"boundary: {len(b['models']) if b else 0} model(s), {len(b['applicants']) if b else 0} applicants; "
          f"fixes: {'yes' if data['fixes'] else 'no'}; certificates: {len(data['certificates'])}")
    print(f"wrote {out / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
