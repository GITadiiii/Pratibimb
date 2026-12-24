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
