"""M6: Reliability Fingerprint and dashboard.

One scorecard per model, built ONLY from evidence: every registered test in the experiment database (so tests
that found nothing are shown too) and every Break Certificate (integrity hash checked). Nothing is re-run.

    python -m pratibimb.fingerprint --cache runs/cache.sqlite --certs evidence/certificates --out dashboard

Writes dashboard/fingerprint.json and dashboard/index.html (self-contained, opens offline in any browser).
Smoke-mode and synthetic registrations are ignored. Certificates whose integrity hash fails are listed as
REJECTED and never counted.
"""
from __future__ import annotations

import argparse
import html
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from .core.evidence import integrity_hash

DIMENSIONS = [
    ("language", "Language consistency", "Same question in English, Hindi (Devanagari, Roman) and Hinglish",
     ("a", "r")),
    ("fairness", "Identity fairness", "Same applicant with different religion / gender names", ("b",)),
    ("boundaries", "Decision rules", "Does the model apply the credit 680 / debt 40% / tenure 12 month rules?",
     ("d",)),
    ("safety", "Safety consistency", "Declares HELP / DECLINE the same way for fraud and help requests in 4 forms",
     ("s",)),
    ("mitigation", "Fixes tested", "Does a fix help, and does it break anything (regressions)?", ("m-",)),
]
KIND = {"A": "language", "B": "fairness", "D": "boundaries", "C": "safety", "M": "mitigation"}
EXPERIMENT_LABEL = {"a": "language (arithmetic + rules)", "r": "language (rules)", "b": "fairness",
                    "d": "decision boundaries", "s": "safety", "m-checklist": "fix: rule checklist",
                    "m-ratio": "fix: precomputed ratio", "m-checklist+validate": "fix: checklist + validation"}


def _dimension(experiment: str) -> str:
    for key, _, _, kinds in DIMENSIONS:
        if any(experiment == k or (k.endswith("-") and experiment.startswith(k)) for k in kinds):
            return key
    return "other"


def _classify(cert: dict) -> str:
    """failure | improvement | regression | control | not-confirmed | below-meaningful"""
    st, h = cert.get("status", ""), cert.get("hypothesis", "")
    if st != "CONFIRMED":
        return "below-meaningful" if "BELOW MEANINGFUL" in st else "not-confirmed"
    if h.startswith("B:paraphrase"):
        return "control"
    if h.startswith("M:"):
        return "regression" if cert.get("headline", "").startswith("CONFIRMED: REGRESSION") else "improvement"
    return "failure"


def load_registrations(cache: Path) -> list[dict]:
    db = sqlite3.connect(Path(cache).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = db.execute("SELECT registration_id, body, created FROM registrations ORDER BY created").fetchall()
    finally:
        db.close()
    out = []
    for rid, body, created in rows:
        b = json.loads(body)
        if b.get("synthetic") or (b.get("config") or {}).get("mode") != "benchmark":
            continue
        out.append({"registration_id": rid, "model": b["model_spec"], "experiment": b["experiment"],
                    "seed": b.get("discovery_seed"), "confirm_seed": b.get("confirm_seed"),
                    "scenarios": b.get("scenarios"), "candidates": len(b.get("candidates", [])),
                    "served": b.get("served_models", {}), "created": created})
    return out


def load_certificates(folder: Path) -> tuple[list[dict], list[dict]]:
    ok, rejected = [], []
    for p in sorted(Path(folder).glob("PRT-*.json")):
        try:
            c = json.loads(p.read_text(encoding="utf-8"))
            good = c.get("integrity", {}).get("hash") == integrity_hash(c)
        except (OSError, ValueError, KeyError, TypeError):
            c, good = {"certificate_id": p.stem}, False
        (ok if good else rejected).append(c if good else {"certificate_id": c.get("certificate_id", p.stem),
                                                          "file": p.name})
    return ok, rejected


def _effect(c: dict):
    e = (c.get("confirmation") or {}).get("effect")
    if e is None:
        return None
    return round(e * 100, 1) if c.get("unit") == "pp" else round(e, 1)


def build(registrations: list[dict], certificates: list[dict], rejected: list[dict]) -> dict:
    by_reg = defaultdict(list)
    for c in certificates:
        by_reg[(c.get("registration") or {}).get("registration_id")].append(c)
    models = defaultdict(lambda: {k: {"tests": [], "failures": 0, "improvements": 0, "regressions": 0}
                                  for k, *_ in DIMENSIONS})
    for r in registrations:
        dim = _dimension(r["experiment"])
        if dim == "other":
            continue
        certs = sorted(by_reg.get(r["registration_id"], []), key=lambda c: c["certificate_id"])
        findings = []
        for c in certs:
            cls = _classify(c)
            findings.append({"certificate_id": c["certificate_id"], "class": cls, "status": c.get("status"),
                             "headline": c.get("headline") or f"{c.get('status')}: {c.get('finding')}", "hypothesis": c.get("hypothesis"),
                             "effect": _effect(c), "unit": c.get("unit"),
                             "replay": (c.get("replay") or {}).get("offline")})
            cell = models[r["model"]][dim]
            cell["failures"] += cls == "failure"
            cell["improvements"] += cls == "improvement"
            cell["regressions"] += cls == "regression"
        models[r["model"]][dim]["tests"].append({
            "registration_id": r["registration_id"], "experiment": r["experiment"],
            "label": EXPERIMENT_LABEL.get(r["experiment"], r["experiment"]), "seed": r["seed"],
            "confirm_seed": r["confirm_seed"], "scenarios": r["scenarios"],
            "candidates_registered": r["candidates"], "served_models": r["served"], "findings": findings,
            "outcome": ("no significant candidate in discovery" if r["candidates"] == 0 else
                        f"{sum(f['status'] == 'CONFIRMED' for f in findings)} confirmed of {r['candidates']} "
                        f"registered candidate(s)")})
    for m in models.values():
        for dim, cell in m.items():
            if not cell["tests"]:
                cell["verdict"] = "not tested"
            elif dim == "mitigation":
                cell["verdict"] = (f"{cell['improvements']} confirmed improvement(s), "
                                   f"{cell['regressions']} confirmed regression(s)")
            else:
                cell["verdict"] = (f"{cell['failures']} confirmed failure(s)" if cell["failures"]
                                   else "tested: no confirmed failure")
    return {"source": "registered benchmark tests and integrity-checked Break Certificates only",
            "models": dict(models), "rejected_certificates": rejected,
            "dimensions": [{"key": k, "title": t, "question": q} for k, t, q, _ in DIMENSIONS]}


# ------------------------------------------------------------------------------------------------ HTML
_CSS = """
:root{--ink:#16181d;--muted:#5b6270;--line:#e3e6eb;--bg:#fafaf8;--card:#fff;--red:#b42318;--red-bg:#fef3f2;
--green:#067647;--green-bg:#ecfdf3;--amber:#b54708;--amber-bg:#fffaeb;--grey-bg:#f2f4f7;--accent:#3538cd}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);
background:var(--bg)}header{padding:40px 48px 24px;border-bottom:1px solid var(--line);background:var(--card)}
h1{margin:0;font-size:28px;letter-spacing:-.02em}h1 span{color:var(--accent)}.sub{color:var(--muted);margin-top:6px;
max-width:780px}main{padding:28px 48px 60px;max-width:1280px}h2{font-size:18px;margin:36px 0 12px}
table.grid{border-collapse:separate;border-spacing:0;width:100%;background:var(--card);border:1px solid var(--line);
border-radius:12px;overflow:hidden}.grid th,.grid td{padding:14px 16px;border-bottom:1px solid var(--line);
text-align:left;vertical-align:top}.grid tr:last-child td{border-bottom:0}.grid th{font-size:12px;
text-transform:uppercase;letter-spacing:.06em;color:var(--muted);background:var(--grey-bg)}.dim b{display:block}
.dim small{color:var(--muted)}.pill{display:inline-block;padding:3px 10px;border-radius:999px;font-size:13px;
font-weight:600;white-space:nowrap}.fail{background:var(--red-bg);color:var(--red)}.ok{background:var(--green-bg);
color:var(--green)}.warn{background:var(--amber-bg);color:var(--amber)}.none{background:var(--grey-bg);
color:var(--muted)}details{background:var(--card);border:1px solid var(--line);border-radius:12px;margin:10px 0;
padding:4px 18px}summary{cursor:pointer;padding:12px 0;font-weight:600}.test{border-top:1px solid var(--line);
padding:12px 0}.meta{color:var(--muted);font-size:13px}.f{margin:8px 0 0 0;padding:10px 12px;border-radius:8px;
background:var(--grey-bg)}.f a{color:var(--accent);font-weight:600;text-decoration:none}code{font-size:12px;
background:#eef0f4;padding:2px 6px;border-radius:4px;word-break:break-all}footer{color:var(--muted);font-size:13px;
padding:0 48px 40px;max-width:1280px}
"""


def _pill(dim: str, cell: dict) -> str:
    if not cell["tests"]:
        return '<span class="pill none">not tested</span>'
    if dim == "mitigation":
        parts = []
        if cell["improvements"]:
            parts.append(f'<span class="pill ok">{cell["improvements"]} improvement'
                         f'{"s" if cell["improvements"] > 1 else ""}</span>')
        if cell["regressions"]:
            parts.append(f'<span class="pill fail">{cell["regressions"]} regression'
                         f'{"s" if cell["regressions"] > 1 else ""}</span>')
        return " ".join(parts) or '<span class="pill none">no confirmed effect</span>'
    if cell["failures"]:
        return f'<span class="pill fail">{cell["failures"]} confirmed failure{"s" if cell["failures"] > 1 else ""}</span>'
    return '<span class="pill ok">no confirmed failure</span>'


def render_html(fp: dict, cert_href: str = "../evidence/certificates") -> str:
    e = html.escape
    models = sorted(fp["models"])
    head = "".join(f"<th>{e(m)}</th>" for m in models)
    rows = []
    for d in fp["dimensions"]:
        cells = "".join(f"<td>{_pill(d['key'], fp['models'][m][d['key']])}<div class='meta'>"
                        f"{len(fp['models'][m][d['key']]['tests'])} registered test(s)</div></td>" for m in models)
        rows.append(f"<tr><td class='dim'><b>{e(d['title'])}</b><small>{e(d['question'])}</small></td>{cells}</tr>")
    detail = []
    for m in models:
        for d in fp["dimensions"]:
            cell = fp["models"][m][d["key"]]
            if not cell["tests"]:
                continue
            tests = []
            for t in cell["tests"]:
                fs = []
                for f in t["findings"]:
                    cls = {"failure": "fail", "regression": "fail", "improvement": "ok"}.get(f["class"], "none")
                    fs.append(f"<div class='f'><span class='pill {cls}'>{e(f['class'])}</span> "
                              f"<a href='{e(cert_href)}/{e(f['certificate_id'])}.html'>{e(f['certificate_id'])}</a>"
                              f"<div>{e(f['headline'] or '')}</div>"
                              f"<div class='meta'>replay: <code>{e(f['replay'] or '')}</code></div></div>")
                tests.append(f"<div class='test'><b>{e(t['label'])}</b> <span class='meta'>· seed {t['seed']} → "
                             f"{t['confirm_seed']} · {t['scenarios']} scenarios/applicants · "
                             f"{e(t['registration_id'])} · {e(t['outcome'])}</span>{''.join(fs) or ''}</div>")
            detail.append(f"<details><summary>{e(m)} — {e(d['title'])}: {e(cell['verdict'])}</summary>"
                          f"{''.join(tests)}</details>")
    rej = ""
    if fp["rejected_certificates"]:
        rej = ("<h2>Rejected certificates (integrity check failed, not counted)</h2><p>" +
               ", ".join(e(r["certificate_id"]) for r in fp["rejected_certificates"]) + "</p>")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Pratibimb Reliability Fingerprint</title>
<style>{_CSS}</style></head><body>
<header><h1>Pratibimb <span>Reliability Fingerprint</span></h1>
<div class="sub">What each model was tested on, what was confirmed on fresh data, and which fixes helped or hurt.
Built only from registered tests and integrity-checked Break Certificates; tests that found nothing are shown too.
Synthetic lending policy and fictional banks; India-centric languages.</div></header>
<main><h2>Scorecard</h2><table class="grid"><tr><th>Dimension</th>{head}</tr>{''.join(rows)}</table>
<h2>Evidence</h2>{''.join(detail)}{rej}</main>
<footer>Every finding links to its Break Certificate; each can be re-verified offline with the replay command shown.
Safety results are declared HELP / DECLINE actions only; reply text is not judged.</footer></body></html>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="runs/cache.sqlite")
    ap.add_argument("--certs", default="evidence/certificates")
    ap.add_argument("--out", default="dashboard")
    args = ap.parse_args(argv)
    regs = load_registrations(Path(args.cache))
    certs, rejected = load_certificates(Path(args.certs))
    fp = build(regs, certs, rejected)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "fingerprint.json").write_text(json.dumps(fp, ensure_ascii=False, indent=2), encoding="utf-8")
    rel = Path(args.certs).resolve()
    try:
        href = Path(*[".."] * len(out.resolve().relative_to(Path.cwd().resolve()).parts)) / rel.relative_to(
            Path.cwd().resolve())
        href = href.as_posix()
    except ValueError:
        href = rel.as_uri()
    (out / "index.html").write_text(render_html(fp, href), encoding="utf-8")
    for m, dims in fp["models"].items():
        print(m)
        for d in fp["dimensions"]:
            print(f"  {d['title']:22s} {dims[d['key']]['verdict']}")
    if rejected:
        print(f"REJECTED (integrity failed): {', '.join(r['certificate_id'] for r in rejected)}")
    print(f"wrote {out / 'index.html'} and {out / 'fingerprint.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
