"""M8: the judge evidence package is allow-listed, self-verifying and detects tampering."""
import json
import sqlite3

from pratibimb import export
from tests.test_m7_demo import EnglishIgnoresCredit, _reviewed, _run  # noqa: F401  (fixture)


def _make(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = EnglishIgnoresCredit()
    gen = model.generate
    model.generate = lambda *a, **kw: gen(*a, **kw).model_copy(update={"model_id": model.model_id})
    _run(tmp_path, model, kind="m-checklist+validate")
    db = sqlite3.connect(tmp_path / "c.sqlite")       # unrelated rows that must NOT be exported
    db.execute("INSERT INTO responses(key,model_id,namespace,variant_id,raw,trial_id) "
               "VALUES('pilot','groq/pilot','pilot-ns','v','secret pilot reply',0)")
    db.execute("INSERT INTO errors(key,model_id,variant_id,trial_id,error) VALUES('k','m','v',0,'boom')")
    db.commit()
    db.close()
    out = tmp_path / "results"
    r = export.export(tmp_path / "c.sqlite", tmp_path / "ev" / "certificates", out)
    return out, r


def test_export_is_allow_listed_and_verifies(tmp_path, monkeypatch, _reviewed):
    out, r = _make(tmp_path, monkeypatch)
    assert r["confirmed"] and export.verify(out) == []
    db = sqlite3.connect(out / "answers.sqlite")
    assert not db.execute("SELECT 1 FROM responses WHERE namespace='pilot-ns'").fetchone()
    assert not db.execute("SELECT 1 FROM errors").fetchone()
    db.close()
    names = {p.name for p in (out / "certificates").iterdir()}
    assert names == {f"{c}{x}" for c in r["confirmed"] for x in (".json", ".html")}
    assert "../certificates/" in (out / "demo" / "index.html").read_text(encoding="utf-8")


def test_tampering_is_detected(tmp_path, monkeypatch, _reviewed):
    out, r = _make(tmp_path, monkeypatch)
    (out / "certificates" / "notes.html").write_text("x", encoding="utf-8")
    assert any("unlisted" in x for x in export.verify(out))
    (out / "certificates" / "notes.html").unlink()
    db = sqlite3.connect(out / "answers.sqlite")
    db.execute("UPDATE responses SET raw = raw || ' '")
    db.commit()
    db.close()
    assert any("changed file: answers.sqlite" in x for x in export.verify(out))


def test_never_overwrites(tmp_path, monkeypatch, _reviewed):
    out, _ = _make(tmp_path, monkeypatch)
    import pytest
    with pytest.raises(FileExistsError):
        export.export(tmp_path / "c.sqlite", tmp_path / "ev" / "certificates", out)
