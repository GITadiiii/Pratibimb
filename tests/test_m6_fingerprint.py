"""M6.1: the fingerprint counts only registered benchmark tests whose certificates pass integrity AND offline replay;
classification uses the numeric effect; missing evidence is never shown as a pass."""
import json
import shutil

from pratibimb.core.evidence import integrity_hash
from pratibimb.fingerprint import (_classify, _snapshot, build, load_certificates, load_registrations,
                                   render_html, unregistered_runs)
from tests.test_m31_regressions import _reviewed  # noqa: F401
from tests.test_m5_mitigation import EnglishIgnoresCredit, _run


def _fp(tmp_path, certs_dir=None):
    cache = tmp_path / "c.sqlite"
    regs = load_registrations(cache)
    snap = _snapshot(cache, tmp_path)
    certs, rejected = load_certificates(certs_dir or tmp_path / "ev" / "certificates", snap)
    return build(regs, certs, rejected, unregistered_runs(cache, regs))


def test_real_run_is_counted_once_and_tampering_or_copies_are_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run(tmp_path, EnglishIgnoresCredit())
    certs = tmp_path / "ev" / "certificates"
    fp = _fp(tmp_path)
    (col,) = fp["models"]
    m = fp["models"][col]["mitigation"]
    assert m["improvements"] >= 2 and m["regressions"] == 0 and not fp["rejected_certificates"]
    assert all(f["replay_verified"] for t in m["tests"] for f in t["findings"])
    first = sorted(certs.glob("PRT-MIT-*.json"))[0]
    shutil.copy(first, certs / "PRT-MIT-00000000.json")                      # renamed copy
    c = json.loads(first.read_text(encoding="utf-8"))
    c["confirmation"]["effect"] = 0.9                                         # edited, checksum updated
    c["integrity"]["hash"] = integrity_hash(c)
    first.write_text(json.dumps(c))
    fp2 = _fp(tmp_path)
    reasons = {r["certificate_id"]: r["reason"] for r in fp2["rejected_certificates"]}
    assert "renamed copy" in reasons["PRT-MIT-00000000"]
    assert "offline replay failed" in reasons[first.stem]
    m2 = fp2["models"][col]["mitigation"]
    assert m2["improvements"] == m["improvements"] - 1 and m2["awaiting"] == 1   # not a pass, not double counted
    assert "awaiting confirmation" in render_html(fp2)


def test_missing_certificate_folder_is_pending_not_green(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run(tmp_path, EnglishIgnoresCredit())
    empty = tmp_path / "none"
    empty.mkdir()
    fp = _fp(tmp_path, empty)
    (col,) = fp["models"]
    cell = fp["models"][col]["mitigation"]
    assert cell["improvements"] == 0 and cell["awaiting"] >= 2 and "awaiting" in cell["verdict"]
    assert "none confirmed" not in render_html(fp).split("Scorecard")[1].split("Evidence")[0] or cell["awaiting"]


def _c(h, effect, status="CONFIRMED"):
    return {"hypothesis": h, "status": status, "confirmation": {"effect": effect}}


def test_classification_uses_numeric_effect_and_direction():
    assert _classify(_c("M:checklist:credit:gap-hi_deva", 0.25)) == ("regression", "language gap WIDENED")
    assert _classify(_c("M:checklist:credit:gap-hi_deva", -0.25))[0] == "improvement"
    assert _classify(_c("M:checklist:tenure:lift-hi_deva", -0.35))[0] == "regression"
    assert _classify(_c("A:penalty-hi_deva", -0.35)) == ("difference", "hi_deva scored HIGHER than English")
    assert _classify(_c("A:penalty-hi_deva", 0.35)) == ("difference", "hi_deva scored LOWER than English")
    assert _classify(_c("D:debt:bias-en", -0.33))[0] == "failure"
    assert _classify(_c("A:NUMBER_FORMAT-vs-paraphrase", -0.10))[0] == "control"
    assert _classify(_c("A:LANGUAGE_SWAP-vs-paraphrase", 0.10))[0] == "difference"
    assert _classify(_c("D:debt:bias-en", -0.33, "NOT CONFIRMED"))[0] == "not-confirmed"


def test_versions_separate_and_bad_records_do_not_crash(tmp_path):
    base = {"experiment": "d", "seed": 1, "confirm_seed": 2, "scenarios": 8, "candidates": 0, "expected": {},
            "namespace": "x", "id_ok": True}
    regs = [dict(base, registration_id="R1", model="ollama:m", served=["m@sha256:aaa"], column="ollama:m",
                 version="aaa"),
            dict(base, registration_id="R2", model="ollama:m", served=["m@sha256:aaa", "m@sha256:bbb"],
                 column="ollama:m [MIXED VERSIONS]", version="aaa, bbb"),
            {"registration_id": "R3", "invalid": "ValidationError: bad"}]
    bad = tmp_path / "certs"
    bad.mkdir()
    (bad / "PRT-BND-1.json").write_text("{not json")
    (bad / "PRT-BND-2.json").write_text(json.dumps([1, 2]))
    certs, rejected = load_certificates(bad, None)
    fp = build(regs, certs, rejected)
    assert set(fp["models"]) == {"ollama:m", "ollama:m [MIXED VERSIONS]"}
    assert len(fp["rejected_certificates"]) == 2 and fp["invalid_registrations"][0]["registration_id"] == "R3"
    assert fp["models"]["ollama:m"]["boundaries"]["verdict"].startswith("no failure confirmed in this sample")
    page = render_html(fp)
    assert "Registrations not counted" in page and "Certificates not counted" in page
