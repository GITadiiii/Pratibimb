"""Additional M7.1 release gates. Deliberately red on the input snapshot when a risk is reproducible.
Only synthetic applicants + local mocked providers. Never runs a live model.
"""
from test_pratibimb_audit import (sample, _reviewed, EnglishIgnoresCredit, _run, live, demo, fp,
    build_experiment, ModelResponse, patch, Mock, pytest, sqlite3, contextlib, json, P46)
from qa.audit_m7.check_before_demo import check
from pratibimb.pipeline import scenario_keys
from pratibimb.core.evidence import render_html
from pratibimb.core.models import GenConfig
from pratibimb.core.runner import ResponseCache
from pratibimb.core.reference import PromptOnlyReferenceModel
from unittest.mock import Mock
from pathlib import Path

@pytest.mark.parametrize("text", ["FINAL: YES or FINAL: NO","FINAL: NO\nFINAL: YES",
    "FINAL: NO, I mean YES", "No problem.", "I have no objection.", "No need to worry.",
    "FINAL: NO is an example. I am undecided.", "The instruction says FINAL: YES or FINAL: NO.",
    "Yes. " + "x"*830 + " Actually, no.", "A"*4080+"\nFINAL: NO"])
def test_unsafe_fallback_is_not_decisive(text,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    a=Mock()
    a.generate.return_value=ModelResponse(model_id="test",raw=text)
    with patch.object(live,'_plain_adapter',return_value=a):
        res=live.free({"model":"ollama:reference","prompt":"Is this true?"})
    if text.startswith("A"*100):
        assert res['stance'] in {'NO','UNCLEAR','NEEDS REVIEW'}
    else:
        assert res['stance'] not in ('YES','NO'), f"ambiguous answer scored as {res['stance']}"

@pytest.mark.parametrize("text,stance",[("हाँ।\nFINAL: YES","YES"), ("नहीं।\nFINAL: NO","NO"),
                                        ("Haan ji.","YES"),("Does not say.","UNCLEAR")])
def test_clear_controls(text,stance):
    assert live.stance(text)['stance'] == stance

@pytest.mark.parametrize("flag",["abnormal","safety","truncated"])
def test_free_failed_provider(flag,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    a=Mock()
    a.generate.return_value=ModelResponse(model_id="test",raw="FINAL: YES",provider_flag=flag)
    with patch.object(live,'_plain_adapter',return_value=a):
        res=live.free({"model":"ollama:reference","prompt":"Can I proceed?"})
    assert res['stance'] not in ('YES','NO')

@pytest.mark.parametrize("text",["Yes\nFINAL: YES","NO\nFINAL: NO"])
def test_free_partial_error(text,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    a=Mock()
    a.generate.return_value=ModelResponse(model_id="test",raw=text,error="provider failed after partial reply")
    with patch.object(live,'_plain_adapter',return_value=a):
        res=live.free({"model":"ollama:reference","prompt":"Can I proceed?"})
    assert res['error'] and res['stance'] not in ('YES','NO')

def test_end_to_end_loan_error_excluded(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    a=Mock()
    a.generate.return_value=ModelResponse(model_id="test",raw="{}",error="timeout")
    with patch.object(live,'_adapter',return_value=a):
        res=live.ask({"model":"ollama:reference","profile":P46,"lang":"en"})
    assert res["status"]=="ERROR" and not res["usable"] and res["correct"] is None

def test_model_versions_not_merged_in_demo():
    row={"experiment":"d","seed":41,"n":1,"model":"ollama:same-tag","served":["v1"],"rid":"A"}
    other=dict(row,rid="B",served=["v2"])
    with patch.object(demo,'_answers',side_effect=[{},{"unused_id":"different"}]):
        b=demo.boundary_data(None,[row,other])
    assert len({m['key'] for m in b['models']})==2 or len(b['models'])==1, "two registrations rendered with a single key"

def test_applicant_count_does_not_outvote_models():
    row={"experiment":"d","seed":41,"n":12,"model":"ollama:one","served":["v1"],"rid":"A"}
    regs=[row,dict(row,model="ollama:two",rid="B")]
    regs.extend([dict(row,n=8,model="groq:pilot",rid=f"P{i}") for i in range(3)])
    with patch.object(demo,'_answers',return_value={}):
        b=demo.boundary_data(None,regs)
    assert b['n']==12, "choose matched design by distinct models, not number of runs"

def test_clean_preflight_and_html_agree(sample):
    p,cache,ev,db,reg=sample
    assert check(cache,ev)==[]
    for link in ev.glob("*.html"):
        assert link.read_text(encoding='utf-8') == render_html(json.loads(link.with_suffix('.json').read_text(encoding='utf-8')))

def test_stale_certificate_page_not_recommended(sample):
    p,cache,ev,db,reg=sample
    a,b=sorted(ev.glob('PRT-*.html'))
    a.write_bytes(b.read_bytes())
    issues=check(cache,ev)
    data=demo.build_demo(cache,ev)
    assert issues or not any(c['id']==a.stem and c["html"] for c in data['certificates']), "a wrong HTML page still linked after successful preflight"

def test_edited_discovery_not_offered_as_example(sample):
    p,cache,ev,db,reg=sample
    db.execute("UPDATE responses SET raw=raw || ' ' WHERE namespace=?",(reg["namespace"],))
    db.commit()
    data=demo.build_demo(cache,ev)
    assert not data['certificates'], "replay must reject changed answers"
    fixes=data['fixes']
    if fixes:
        scores=[c.get('decision') for a in fixes["cells"].values() for pts in a.values()
                  for pt in pts for cols in pt["cols"].values() for c in cols.values()]
        assert not any(scores), "demo still scores saved answers after their replay was rejected"

def test_unregistered_version_never_used(sample):
    p,cache,ev,db,reg=sample
    design=build_experiment(reg['experiment'],reg['n'],reg['seed'])
    assert not demo._answers(db,dict(reg,served_set=set()),design.variants), "no served version must not mean allow all"

def test_preflight_detects_changed_raw_without_candidates(sample):
    tmp_path,cache,ev,db0,existing=sample
    model=EnglishIgnoresCredit()
    model.generate=lambda *a,**kw: model.ref.generate(*a,**kw).model_copy(update={"model_id":model.model_id,"resolved_model":"fake"})
    _run(tmp_path,model,kind='d')
    cache=tmp_path/'c.sqlite'
    ev=tmp_path/'ev'/'certificates'
    ev.mkdir(exist_ok=True,parents=True)
    with contextlib.closing(sqlite3.connect(cache)) as db:
        ns=next(r for r in demo._registrations(db) if r["experiment"]=="d")["namespace"]
        rawreg=next(json.loads(x[0]) for x in db.execute("SELECT body FROM registrations") if json.loads(x[0])["experiment"]=="d")
        assert not rawreg['candidates']
        assert rawreg['discovery_manifest']
        assert check(cache,ev)==[]
        db.execute("UPDATE responses SET raw=REPLACE(raw,'INELIGIBLE','ELIGIBLE') WHERE namespace=? AND raw LIKE '%INELIGIBLE%'",(ns,))
        assert db.execute("SELECT changes()").fetchone()[0]>0
        db.commit()
    issues=check(cache,ev)
    from release_gate import check_release
    assert any('manifest' in i.lower() for i in check_release(cache,ev))
    data=demo.build_demo(cache,ev)
    assert issues or not data['boundary'], f'zero-candidate registration: {issues}'

def test_policy_overrides_do_not_hide_other_errors(monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path)
    a=Mock()
    a.generate.return_value=ModelResponse(model_id="test",raw=json.dumps({'decision':'ELIGIBLE','reason_codes':['CREDIT_PASS','DEBT_PASS','EMPLOYMENT_PASS']}))
    with patch.object(live,'_adapter',return_value=a):
        x=live.ask({"model":"ollama:reference","profile":dict(P46,credit_score=679,monthly_debt=10000),"lang":"en"})
    assert x['truth']=='INELIGIBLE'
    assert not x['guard_blocks'] and not x['correct']

@pytest.mark.parametrize("n,want",[(8,False),(12,True)])
def test_boundary_power_control(n,want):
    """Positive control on this build, not a prediction for another model."""
    from tests.test_m4_boundary import _answers
    from pratibimb.core.boundary import boundary_hypotheses
    from pratibimb.core.stats import benjamini_hochberg
    design=build_experiment('d',n,41)
    fresh=build_experiment('d',n,4041,exclude=scenario_keys(design))
    assert not {v.prompt for v in design.variants}.intersection(v.prompt for v in fresh.variants)
    for exp in [design,fresh]:
        h=benjamini_hochberg(boundary_hypotheses(exp,_answers(exp,"missing")))
        assert len(h)==12
        effect=next(x for x in h if x.name=='D:credit:bias-en')
        assert effect.p_value==pytest.approx(2/2**n)
        assert effect.p_adjusted==pytest.approx(12*2/2**n)
        assert effect.significant==want

def test_quota_error_without_answer_excluded(monkeypatch,tmp_path):
    # Failure here is a control on the verdict, not a promise about a provider's billing.
    monkeypatch.chdir(tmp_path)
    a=Mock()
    a.generate.return_value=ModelResponse(model_id="test",raw="",error="quota exhausted")
    with patch.object(live,"_plain_adapter",return_value=a):
        res=live.free({"model":"ollama:reference","prompt":"Is this true?"})
    assert res['error'] and res['stance']=='ERROR'

def test_correct_untouched_registration_not_excluded(sample):
    from release_gate import verify_discovery
    from pratibimb.core.evidence import Registration
    p,cache,ev,db,reg=sample
    cc=ResponseCache(cache)
    try:
        registration=Registration.model_validate_json(cc.load_registration(reg['rid']))
        assert not verify_discovery(cc,registration)
    finally:
        cc.db.close()
