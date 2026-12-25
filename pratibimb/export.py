"""Judge evidence package: a small, self-checking folder a judge can open and verify OFFLINE on another computer.

    python -m pratibimb.export --cache runs/cache.sqlite --certs evidence/certificates --out results
    python -m pratibimb.export --verify results                   # on any computer with the repository

What goes in (an allow-list, nothing else):
  certificates/   the confirmed, replay-verified certificates only (JSON + its matching proof page)
  answers.sqlite  a NEW database holding only the registrations, manifests, discovery locks and saved model
                  answers those certificates and the demo tables need. No error log, call counts, live log,
                  pilot runs, keys or other experiments (safety replies are never included).
  demo/, dashboard/  rebuilt FROM answers.sqlite, with links into certificates/
  VERIFY.md, manifest.json  how to check it, and a SHA-256 for every file

The export is verified before it is reported as written: every certificate must replay against answers.sqlite,
and the rebuilt demo must show the same confirmed IDs and classes as the original. The original database and
certificate folder are only read.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

from . import demo
from .portable import offline_command, proof_html
from . import fingerprint as fp

DEMO_KINDS = ("d", "m-checklist+validate")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _verified(cache: Path, certs: Path) -> tuple[dict, list[dict]]:
    """{certificate_id: class} that pass registration, integrity, page and offline replay checks, and the regs."""
    with tempfile.TemporaryDirectory(prefix="prt-export-", ignore_cleanup_errors=True) as tmp:
        snap = fp._snapshot(cache, Path(tmp))
        regs = fp.load_registrations(snap)
        ok, bad = fp.load_certificates(certs, snap)
        board = fp.build(regs, ok, bad, [], replay_checked=True)
        gc.collect()
    out = {}
    for dims in board["models"].values():
        for cell in dims.values():
            for t in cell["tests"]:
                for f in t["findings"]:
                    if f["status"] == "CONFIRMED" and f["replay_verified"]:
                        out[f["certificate_id"]] = f["class"]
    return out, regs


def _copy_answers(src: Path, dst: Path, reg_ids: set[str]) -> dict:
    """Allow-listed copy: only the named registrations and exactly their answers (discovery + confirmation)."""
    s = sqlite3.connect(src.resolve().as_uri() + "?mode=ro", uri=True)
    from .core.runner import ResponseCache
    ResponseCache(dst).db.close()                       # create the normal schema
    d = sqlite3.connect(dst)
    counts = {"registrations": 0, "manifests": 0, "discovery_locks": 0, "responses": 0}
    try:
        for rid in sorted(reg_ids):
            row = s.execute("SELECT registration_id, body, created FROM registrations WHERE registration_id=?",
                            (rid,)).fetchone()
            body = json.loads(row[1])
            d.execute("INSERT INTO registrations VALUES (?,?,?)", row)
            counts["registrations"] += 1
            spaces = {body["namespace"]}
            for m in s.execute("SELECT namespace, registration_id, manifest, created FROM manifests "
                               "WHERE registration_id=?", (rid,)):
                d.execute("INSERT OR IGNORE INTO manifests VALUES (?,?,?,?)", m)
                spaces.add(m[0])
                counts["manifests"] += 1
            for k in s.execute("SELECT discovery_key, registration_id, created FROM discovery_locks "
                               "WHERE registration_id=?", (rid,)):
                d.execute("INSERT OR IGNORE INTO discovery_locks VALUES (?,?,?)", k)
                counts["discovery_locks"] += 1
            cols = [c[1] for c in s.execute("PRAGMA table_info(responses)")]
            q = f"SELECT {','.join(cols)} FROM responses WHERE namespace=? AND model_id=?"
            for ns in sorted(spaces):
                for r in s.execute(q, (ns, body["config"]["model_id"])):
                    d.execute(f"INSERT OR IGNORE INTO responses ({','.join(cols)}) VALUES "
                              f"({','.join('?' * len(cols))})", r)
                    counts["responses"] += 1
        d.commit()
        d.execute("VACUUM")
    finally:
        s.close()
        d.close()
    return counts


def verify(folder: Path) -> list[str]:
    """Checks a package on its own: file hashes, every certificate replays against its answers.sqlite, and the
    demo built from it shows exactly the confirmed IDs. Empty list = OK."""
    folder = Path(folder)
    issues = []
    try:
        man = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ["manifest.json missing or unreadable"]
    for rel, h in man["files"].items():
        p = folder / rel
        if not p.is_file():
            issues.append(f"missing file: {rel}")
        elif _sha(p) != h:
            issues.append(f"changed file: {rel}")
    listed = set(man["files"])
    for p in folder.rglob("*"):
        rel = p.relative_to(folder).as_posix()
        if p.is_file() and rel not in listed and rel != "manifest.json":
            issues.append(f"unlisted file: {rel}")
    if issues:
        return issues
    found, _ = _verified(folder / "answers.sqlite", folder / "certificates")
    if found != man["confirmed"]:
        issues.append(f"replayed {len(found)} certificates, manifest lists {len(man['confirmed'])}")
    data = demo.build_demo(folder / "answers.sqlite", folder / "certificates")
    if {c["id"]: c["class"] for c in data["certificates"]} != man["confirmed"]:
        issues.append("demo IDs or classes differ from the replayed certificates")
    if data["withheld"] or data["evidence"] != "verified":
        issues.append(f"demo evidence state is {data['evidence']}, withheld tables: {len(data['withheld'])}")
    return issues


def export(cache: Path, certs: Path, out: Path) -> dict:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; choose a new folder (nothing is overwritten)")
    confirmed, regs = _verified(cache, certs)
    if not confirmed:
        raise ValueError("no replay-verified confirmed certificate: nothing to export")
    need = {r["registration_id"] for r in regs if "expected" in r and set(r["expected"]) & set(confirmed)}
    db = sqlite3.connect(cache.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        need |= {r["rid"] for r in demo._registrations(db) if r["experiment"] in DEMO_KINDS}
    finally:
        db.close()
    (out / "certificates").mkdir(parents=True)
    for cid in sorted(confirmed):
        js = out / "certificates" / (cid + ".json")
        shutil.copy2(certs / js.name, js)
        js.with_suffix(".html").write_text(proof_html(json.loads(js.read_bytes())), encoding="utf-8", newline="\n")
    counts = _copy_answers(cache, out / "answers.sqlite", need)
    data = demo.build_demo(out / "answers.sqlite", out / "certificates")
    for c in data["certificates"]:
        c["replay"] = offline_command(c["id"])
    (out / "demo").mkdir()
    (out / "demo" / "index.html").write_text(demo.render(data, "../certificates"), encoding="utf-8", newline="\n")
    with tempfile.TemporaryDirectory(prefix="prt-export-", ignore_cleanup_errors=True) as tmp:
        snap = fp._snapshot(out / "answers.sqlite", Path(tmp))
        regs2 = fp.load_registrations(snap)
        ok, bad = fp.load_certificates(out / "certificates", snap)
        board = fp.build(regs2, ok, bad, [], replay_checked=True)
        gc.collect()
    (out / "dashboard").mkdir()
    (out / "dashboard" / "index.html").write_text(fp.render_html(board, "../certificates", packaged=True), encoding="utf-8", newline="\n")
    (out / "VERIFY.md").write_text(_verify_md(confirmed, counts), encoding="utf-8", newline="\n")
    files = {p.relative_to(out).as_posix(): _sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
    (out / "manifest.json").write_text(json.dumps({"confirmed": dict(sorted(confirmed.items())), "rows": counts,
                                                   "files": files}, indent=1), encoding="utf-8", newline="\n")
    problems = verify(out)
    if problems:
        raise RuntimeError("export failed its own verification: " + "; ".join(problems[:5]))
    return {"confirmed": confirmed, "rows": counts}


def _verify_md(confirmed: dict, counts: dict) -> str:
    from collections import Counter
    c = Counter(confirmed.values())
    return f"""# Pratibimb evidence package

Open `demo/index.html` (the saved failures, fixes and evidence) and `dashboard/index.html` (the per-model
fingerprint) in a browser. No internet, model or API key is needed.

**What it contains:** {len(confirmed)} confirmed results that passed integrity checks and offline replay:
{c.get('failure', 0)} decision-rule failures, {c.get('difference', 0)} language differences,
{c.get('improvement', 0)} fix improvements, {c.get('regression', 0)} fix regression(s) and {c.get('control', 0)}
control comparisons (the model stayed stable; not failures). Results can share observations, so they are not
{len(confirmed)} independent bugs. Synthetic applicants and a fictional lending policy only.

`answers.sqlite` holds only what these results and the demo tables need: {counts['registrations']} registered
experiment plans, {counts['manifests']} answer manifests and {counts['responses']} saved model answers. Nothing else
from the original run database is included.

## Check it yourself (offline)

From a clone of https://github.com/GITadiiii/Pratibimb with this folder at `results/`:

    pip install -r requirements.txt
    python -m pratibimb.export --verify results

This re-hashes every file, replays every certificate against `answers.sqlite` and rebuilds the demo to confirm it
shows exactly these results. To replay one certificate:

    python -m pratibimb.replay results/certificates/<ID>.json --cache results/answers.sqlite

Replay re-checks the statistics and the registration against the saved answers; it does not ask a model again.
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="runs/cache.sqlite")
    ap.add_argument("--certs", default="evidence/certificates")
    ap.add_argument("--out", default="results")
    ap.add_argument("--verify", metavar="FOLDER", help="check an existing package instead of writing one")
    a = ap.parse_args(argv)
    if a.verify:
        problems = verify(Path(a.verify))
        for x in problems:
            print("CHECK:", x)
        print("STOP: package does not verify." if problems else "PASS: every file, certificate and demo result "
                                                                  "in the package verifies offline.")
        return 1 if problems else 0
    try:
        r = export(Path(a.cache), Path(a.certs), Path(a.out))
    except (FileExistsError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"STOP: {exc}")
        return 1
    from collections import Counter
    print(f"wrote {a.out}: {len(r['confirmed'])} certificates {dict(Counter(r['confirmed'].values()))}; "
          f"answers: {r['rows']}")
    print("PASS: the package verified itself (hashes, offline replay of every certificate, demo IDs).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
