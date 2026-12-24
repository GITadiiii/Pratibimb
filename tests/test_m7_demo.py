"""M7: the demo page is built only from saved answers and shows the policy decision next to each model answer."""
import json

from pratibimb.demo import build_demo, render
from tests.test_m31_regressions import _reviewed  # noqa: F401
from tests.test_m5_mitigation import EnglishIgnoresCredit, _run


def test_demo_uses_saved_answers_and_marks_wrong_decisions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run(tmp_path, EnglishIgnoresCredit(), kind="m-checklist+validate")
    data = build_demo(tmp_path / "c.sqlite", tmp_path / "ev" / "certificates")
    assert data["boundary"] is None and data["fixes"]["model"] == "groq:fake"
    head = data["fixes"]["applicants"][0]["id"]
    credit = data["fixes"]["cells"][head]["credit"]
    below = [p for p in credit if p["truth"] == "INELIGIBLE"]
    assert below and all(p["cols"]["en"]["none"]["decision"] == "ELIGIBLE" for p in below)      # planted fault
    assert all(p["cols"]["en"]["checklist"]["decision"] == "INELIGIBLE" for p in below)        # fixed by the fix
    assert all(p["prompt"]["en"]["none"] and p["cols"]["en"]["none"]["raw"] for p in credit)
    page = render(data, "../evidence/certificates")
    blob = json.loads(page.split('id="data">')[1].split("</script>")[0].replace("<\\/", "</"))
    assert blob["fixes"]["cells"][head]["credit"][0]["truth"] in ("ELIGIBLE", "INELIGIBLE")
    assert "Open certificate PRT-MIT-" in page


def test_demo_shows_only_replayed_findings_and_exact_answers(tmp_path, monkeypatch):
    import sqlite3
    monkeypatch.chdir(tmp_path)
    _run(tmp_path, EnglishIgnoresCredit(), kind="m-checklist+validate")
    before = build_demo(tmp_path / "c.sqlite", tmp_path / "ev" / "certificates")
    assert before["certificates"] and not before["not_counted"]
    db = sqlite3.connect(tmp_path / "c.sqlite")                      # remove the held-out (confirmation) answers
    db.execute("DELETE FROM responses WHERE namespace LIKE '%-confirm-%'")
    db.commit()
    db.close()
    after = build_demo(tmp_path / "c.sqlite", tmp_path / "ev" / "certificates")
    assert after["certificates"] == [] and len(after["not_counted"]) == len(before["certificates"])
    assert "Not in this comparison" in render(after, "x")


def test_demo_never_borrows_another_models_answers(tmp_path, monkeypatch):
    import sqlite3
    monkeypatch.chdir(tmp_path)
    _run(tmp_path, EnglishIgnoresCredit(), kind="m-checklist+validate")
    db = sqlite3.connect(tmp_path / "c.sqlite")
    db.execute("UPDATE responses SET resolved_model='other/model'")  # served by a model version the run never registered
    db.commit()
    db.close()
    data = build_demo(tmp_path / "c.sqlite", tmp_path / "ev" / "certificates")
    pts = [p for h in data["fixes"]["cells"].values() for r in h.values() for p in r]
    assert all(c.get("decision") is None for p in pts for rep in p["cols"].values() for c in rep.values())
