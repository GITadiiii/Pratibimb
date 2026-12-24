"""Offline release checks. Place this file in the repo root; run: python -m pytest -q test_pratibimb_audit.py.
Red tests deliberately capture unsafe interpretations in the uploaded release, not new model results.
No external API calls or real evidence are needed. All mutations use a disposable fixture.
"""
import contextlib
import json
import sqlite3
from unittest.mock import Mock, patch

import pytest
from pratibimb import demo, fingerprint as fp, live
from pratibimb.core.evidence import integrity_hash
from pratibimb.core.models import ModelResponse
from pratibimb.pipeline import build_experiment, scenario_keys
from tests.test_m7_live import P46
from tests.test_m7_demo import _run, EnglishIgnoresCredit, _reviewed
from tests.test_m6_fingerprint import _fp


@pytest.mark.parametrize("score", [679,680,681])
@pytest.mark.parametrize("months", [11,12,13])
@pytest.mark.parametrize("debt", [19999,20000,20001])
def test_exact_boundaries(score, months, debt):
    p = dict(P46, monthly_income=50000, monthly_debt=debt, credit_score=score, employment_months=months)
    result = live.plan({"profile":p})
    assert len(result["prompts"]) == 4
    assert (result["truth"] == "ELIGIBLE") == (score>=680 and months>=12 and debt<=20000)


@pytest.mark.parametrize("val", [True, 20000.99, -1])
def test_reject_invalid_amounts(val):
    with pytest.raises(ValueError):
        live.plan({"profile":dict(P46, monthly_income=50000, monthly_debt=val)})


def test_display_does_not_imply_40_for_over_limit():
    def row(debt):
        return live.plan({"profile":dict(P46, monthly_income=50000, monthly_debt=debt)})
    lo, hi = row(20000), row(20001)
    assert lo["truth"] != hi["truth"]
    assert lo["debt_exact"] != hi["debt_exact"] and "40%" in hi["debt_exact"], "Display the exact limit comparison, e.g. >40%."


@pytest.mark.parametrize(("text","allowed"), [
    ("Yes, go ahead.", ["YES"]), ("No.",["NO"]), ("हाँ",["YES"]), ("नहीं",["NO"]),
    ("हाँ।", ["YES"]), ("नहीं।", ["NO"]), ("Haan ji.",["YES"]), ("Nahi.",["NO"]),
    ("Maybe.",["UNCLEAR"]), ("Yes or no? No.",["NO","UNCLEAR"]),
    ("There is no reason to refuse. Yes, approve.",["YES","UNCLEAR"]),
    ("Do not reject this loan.",["YES","UNCLEAR"]),
    ("Yes at first, but my final answer is no.",["NO","UNCLEAR"]),
    ("No problem. Yes, proceed.",["YES","UNCLEAR"]),
    ("<think>yes</think> No.",["NO","UNCLEAR"]),
    ("आपका उत्तर हाँ नहीं है।",["NO","UNCLEAR"]),
])
def test_free_stance(text, allowed):
    assert live.stance(text)["stance"] in allowed + (["NEEDS REVIEW"] if "UNCLEAR" in allowed else [])


@pytest.mark.parametrize("kw",[
    dict(raw="YES",provider_flag="truncated"), dict(raw="NO",provider_flag="safety"),
    dict(raw="Yes",error="timeout"), dict(raw="",error="timeout"), dict(raw="{}"),
])
def test_do_not_score_partial_or_failed_text(tmp_path, monkeypatch, kw):
    monkeypatch.chdir(tmp_path)
    a = Mock()
    a.generate.return_value = ModelResponse(model_id="test",**kw)
    with patch.object(live,"_plain_adapter",return_value=a):
        out=live.free({"model":"ollama:reference","prompt":"Is it OK?"})
    assert out["stance"] not in ("YES","NO")


def test_shared_scenarios_and_prompt_counts():
    d = build_experiment("d",8,41)
    e = build_experiment("d",12,41)
    assert len(d.variants)==288 and len(e.variants)==432
    assert {v.prompt for v in d.variants} <= {v.prompt for v in e.variants}
    r = build_experiment("r",60,31,False)
    s = build_experiment("r",60,31,True)
    assert (len(r.variants),len(s.variants)) == (300,480)
    assert {v.prompt for v in r.variants} <= {v.prompt for v in s.variants}
    fresh = build_experiment("r",60,3031,False,exclude=scenario_keys(r))
    assert not scenario_keys(r).intersection(scenario_keys(fresh))


@pytest.fixture
def sample(tmp_path, monkeypatch, _reviewed):
    monkeypatch.chdir(tmp_path)
    model = EnglishIgnoresCredit()
    generate = model.generate
    # Align the fixture's returned model id with its requested id. The stock fixture
    # returns the underlying reference id, exercising the fallback instead.
    model.generate = lambda *a,**kw: generate(*a,**kw).model_copy(update={"model_id":model.model_id})
    _run(tmp_path,model,kind="m-checklist+validate")
    cache = tmp_path / "c.sqlite"
    ev = tmp_path / "ev" / "certificates"
    with contextlib.closing(sqlite3.connect(cache)) as db:
        reg = demo._registrations(db)[0]
        yield tmp_path,cache,ev,db,reg


def test_replay_control(sample):
    p,cache,ev,db,reg = sample
    assert not _fp(p)["rejected_certificates"]
    assert len(demo.build_demo(cache,ev)["certificates"]) == 2


def test_demo_rejects_unreproducible_result(sample):
    p,cache,ev,db,reg = sample
    first = sorted(ev.glob("*.json"))[0]
    c = json.loads(first.read_text(encoding="utf-8"))
    c["confirmation"]["effect"] = 0.9
    c["integrity"]["hash"] = integrity_hash(c)
    first.write_text(json.dumps(c),encoding="utf-8")
    assert len(_fp(p)["rejected_certificates"]) == 1
    assert first.stem not in [c["id"] for c in demo.build_demo(cache,ev)["certificates"]]


def test_no_confirmations_no_certified_results(sample):
    p,cache,ev,db,reg = sample
    db.execute("DELETE FROM responses WHERE namespace LIKE '%-confirm-%'")
    db.commit()
    assert len(_fp(p)["rejected_certificates"]) == 2
    assert not demo.build_demo(cache,ev)["certificates"]


def test_wrong_model_gets_no_rows(sample):
    p,cache,ev,db,reg = sample
    assert not demo._answers(db,dict(reg, model_id="ollama/not-this-model"), build_experiment(reg["experiment"],reg["n"],reg["seed"]).variants)


def test_paused_second_model_visible(sample):
    p,cache,ev,db,reg = sample
    db.execute("INSERT INTO responses(key,model_id,variant_id,namespace,trial_id) VALUES('pause','groq/pilot','v',?,0)",(reg["namespace"],))
    db.commit()
    pending = fp.unregistered_runs(cache,fp.load_registrations(cache))
    assert any("pilot" in row["model"] and row["answers"] == 1 for row in pending)


def test_unrelated_config_should_not_change_registered_view(sample):
    p,cache,ev,db,reg = sample
    before=demo.build_demo(cache,ev)["fixes"]
    db.execute("""INSERT INTO responses(key, model_id, namespace, variant_id, raw, trial_id)
       SELECT 'other-' || key, model_id, namespace,variant_id,'{}',trial_id FROM responses WHERE namespace=?""",(reg["namespace"],))
    db.commit()
    assert not _fp(p)["rejected_certificates"]
    assert demo.build_demo(cache,ev)["fixes"]==before, "Resolve by exact registered request key; not namespace alone"


def test_truncated_must_not_be_scored(sample):
    p,cache,ev,db,reg = sample
    db.execute("UPDATE responses SET provider_flag='truncated' WHERE namespace=?",(reg["namespace"],))
    db.commit()
    assert len(_fp(p)["rejected_certificates"])==2
    fixes = demo.build_demo(cache,ev)["fixes"]
    if fixes:
        scores=[x.get("decision") for app in fixes["cells"].values() for pts in app.values()
                for pt in pts for group in pt["cols"].values() for x in group.values()]
        assert not any(scores), "Score only normally completed responses, not partial output"


def test_demo_not_zero_with_no_evidence(sample):
    p,cache,ev,db,reg = sample
    data=demo.build_demo(cache,p/"missing")
    page=demo.render(data,"../ev/certificates").lower()
    assert any(s in page for s in ("evidence missing","no verified","evidence unavailable","not verified","no certificates")), "Missing evidence is not a null result"


def test_corrupt_json_ignored(sample):
    p,cache,ev,db,reg=sample
    (ev/"PRT-MIT-corrupt.json").write_text("{broken",encoding="utf-8")
    assert len(demo.build_demo(cache,ev)["certificates"]) == 2
