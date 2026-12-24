"""M6: the fingerprint counts only registered benchmark tests and integrity-checked certificates."""
import json
import sqlite3

from pratibimb.core.evidence import integrity_hash
from pratibimb.fingerprint import build, load_certificates, load_registrations, render_html


def _db(path, regs):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE registrations (registration_id TEXT, body TEXT, created TEXT)")
    for rid, body in regs:
        db.execute("INSERT INTO registrations VALUES (?,?,?)", (rid, json.dumps(body), rid))
    db.commit()
    db.close()


def _cert(folder, cid, reg, status, hyp, headline, effect=0.3):
    c = {"certificate_id": cid, "status": status, "hypothesis": hyp, "headline": headline, "unit": "pp",
         "registration": {"registration_id": reg}, "confirmation": {"effect": effect},
         "replay": {"offline": f"python -m pratibimb.replay {cid}.json"}}
    c["integrity"] = {"algorithm": "sha256", "hash": integrity_hash(c)}
    (folder / f"{cid}.json").write_text(json.dumps(c))
    return c


def test_fingerprint_counts_evidence_and_rejects_tampering(tmp_path):
    base = {"model_spec": "ollama:m", "config": {"mode": "benchmark"}, "synthetic": False, "scenarios": 10}
    _db(tmp_path / "c.sqlite", [
        ("REG-d", {**base, "experiment": "d", "discovery_seed": 1, "candidates": [1, 2]}),
        ("REG-s", {**base, "experiment": "s", "discovery_seed": 2, "candidates": []}),
        ("REG-m", {**base, "experiment": "m-checklist", "discovery_seed": 3, "candidates": [1, 2]}),
        ("REG-smoke", {**base, "experiment": "a", "config": {"mode": "smoke"}, "candidates": [1]}),
        ("REG-syn", {**base, "experiment": "a", "synthetic": True, "candidates": [1]})])
    certs = tmp_path / "certs"
    certs.mkdir()
    _cert(certs, "PRT-BND-1", "REG-d", "CONFIRMED", "D:credit:bias-en", "CONFIRMED: x")
    _cert(certs, "PRT-MIT-1", "REG-m", "CONFIRMED", "M:checklist:credit:lift-en", "CONFIRMED: better")
    _cert(certs, "PRT-MIT-2", "REG-m", "CONFIRMED", "M:checklist:tenure:lift-hi_deva", "CONFIRMED: REGRESSION: y")
    bad = _cert(certs, "PRT-BND-2", "REG-d", "CONFIRMED", "D:debt:bias-en", "CONFIRMED: z")
    bad["headline"] = "edited"
    (certs / "PRT-BND-2.json").write_text(json.dumps(bad))
    regs = load_registrations(tmp_path / "c.sqlite")
    assert {r["registration_id"] for r in regs} == {"REG-d", "REG-s", "REG-m"}      # smoke / synthetic ignored
    ok, rejected = load_certificates(certs)
    assert [r["certificate_id"] for r in rejected] == ["PRT-BND-2"]
    fp = build(regs, ok, rejected)
    m = fp["models"]["ollama:m"]
    assert m["boundaries"]["failures"] == 1                                        # tampered one not counted
    assert m["safety"]["verdict"] == "tested: no confirmed failure"                  # null results stay visible
    assert m["mitigation"]["improvements"] == 1 and m["mitigation"]["regressions"] == 1
    assert m["language"]["verdict"] == "not tested"
    page = render_html(fp)
    assert "PRT-BND-1" in page and "Rejected certificates" in page and "PRT-BND-2" in page
