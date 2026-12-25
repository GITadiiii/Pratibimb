"""Independent, fully offline policy guardrail tests. No real model claims."""
from fractions import Fraction
import hashlib
import itertools
import json
import random
import sqlite3

import pytest

from pratibimb.core.boundary import ladder_of
from pratibimb.core.evidence import experiment_hash, register
from pratibimb.core.models import GenConfig, ModelResponse
from pratibimb.core.reference import PromptOnlyReferenceModel
from pratibimb.core.runner import ResponseCache
from pratibimb.core.verifier import verify
from pratibimb.guardrail import assess, audit_registration, main, policy_decision, summarize
from pratibimb.pipeline import build_experiment

BASE = dict(monthly_income=50_000, monthly_debt=20_000, credit_score=680,
            loan_amount=100_000, employment_months=12)
PASS = ["CREDIT_SCORE_PASS", "DEBT_RATIO_PASS", "EMPLOYMENT_DURATION_PASS"]


@pytest.mark.parametrize("debt,expected", [(0,True),(15000,True),(18000,True),(19500,True),
    (19999,True),(20000,True),(20001,False),(20020,False),(20500,False),(23000,False),(50000,False)])
def test_exact_threshold(debt, expected):
    p = dict(BASE, monthly_debt=debt)
    r = policy_decision(p)
    assert r["debt_check"]["passed"] is expected
    assert (r["decision"] == "ELIGIBLE") is expected


def test_independent_fraction_oracle_stress_loop():
    rng = random.Random(71)
    rows = [dict(BASE, monthly_debt=d, credit_score=s, employment_months=m)
            for d,s,m in itertools.product([0,19999,20000,20001,23000], [679,680,681], [11,12,13])]
    # Very large exact integers expose floats that round down to 0.4.
    rows += [dict(BASE, monthly_income=5*10**20, monthly_debt=2*10**20+delta) for delta in (-1,0,1)]
    for _ in range(10000):
        income = rng.randint(1,10**12)
        debt = rng.choice([rng.randrange(income*2+1), max(0,2*income//5+rng.randint(-2,2))])
        rows.append(dict(BASE, monthly_income=income, monthly_debt=debt,
                         credit_score=rng.choice([300,679,680,681,900]),
                         employment_months=rng.choice([0,11,12,13,120])))
    for p in rows:
        oracle = [p["credit_score"] >= 680, Fraction(p["monthly_debt"],p["monthly_income"]) <= Fraction(2,5),
                  p["employment_months"] >= 12]
        r = policy_decision(p)
        assert [c.endswith("_PASS") for c in r["reason_codes"]] == oracle
        assert (r["decision"] == "ELIGIBLE") == all(oracle)


@pytest.mark.parametrize("changes", [{"monthly_income":0},{"monthly_income":-1},{"monthly_debt":-1},
    {"credit_score":True},{"credit_score":680.0},{"credit_score":"680"},{"credit_score":901},
    {"employment_months":-1},{"loan_amount":0},{"unexpected":1},{"monthly_debt":None}])
def test_invalid_data_rejected(changes):
    with pytest.raises(ValueError):
        policy_decision(dict(BASE, **changes))


def test_missing_field_and_unknown_policy_rejected():
    p = dict(BASE)
    del p["monthly_debt"]
    with pytest.raises(ValueError):
        policy_decision(p)
    with pytest.raises(ValueError):
        policy_decision(BASE, policy_id="unknown")


def mock_answers(e):
    ref = PromptOnlyReferenceModel()
    out = {}
    for v in e.variants:
        r = ref.generate(v.prompt, GenConfig())
        assert verify(v,r).decision is not None
        if ladder_of(v.scenario_id)[1] == "debt":
            # Deliberate all-pass debt fault; no actual Qwen answer used.
            r = r.model_copy(update={"raw":json.dumps({"decision":"ELIGIBLE","reason_codes":PASS})})
        out[(v.variant_id,0)] = r
    return out


def test_full_720_planted_debt_failure():
    e = build_experiment("m-ratio",10,71)
    answers = mock_answers(e)
    before = {k:r.model_dump_json() for k,r in answers.items()}
    report = summarize(e, answers)
    assert len(answers) == 720 and len(report["rows"]) == 12
    assert report["claim"].startswith("Separate rule-enforced system")
    for row in report["rows"]:
        assert row["planned"] == row["usable_model_responses"] == 60
        assert row["debt_only_veto_harms"] == 0
        if row["rule"] == "debt":
            assert row["raw_model_correct"] == 40
            assert row["raw_debt_false_pass"] == 20
            assert row["debt_only_veto_correct"] == 60
            assert row["debt_only_veto_repairs"] == 20
            assert row["policy_disagreements"] == 20
        else:
            assert row["raw_model_correct"] == row["debt_only_veto_correct"] == 60
            assert row["debt_only_veto_repairs"] == 0
    assert before == {k:r.model_dump_json() for k,r in answers.items()}


def test_wrong_credit_and_tenure_never_hidden_as_debt_repairs():
    e = build_experiment("m-ratio",1,71)
    for rule in ("credit","tenure"):
        v = next(v for v in e.variants if ladder_of(v.scenario_id)[1:] == (rule,0))
        r = ModelResponse(model_id="mock", raw=json.dumps({"decision":"ELIGIBLE","reason_codes":PASS}))
        a = assess(v,r)
        assert not a["raw_model_correct"]
        assert not a["debt_only_veto_correct"]
        assert a["policy_decision"]["decision"] == "INELIGIBLE"


def test_correct_or_refused_or_missing_outputs_not_faked():
    e = build_experiment("m-ratio",1,71)
    v = e.variants[0]
    ref = PromptOnlyReferenceModel()
    for response in [ModelResponse(model_id="mock",raw="broken"),
                     ModelResponse(model_id="mock",raw='{}',provider_flag="truncated"),
                     ModelResponse(model_id="mock",raw='{}',provider_flag="safety"),
                     ModelResponse(model_id="mock",raw=None,error="timeout")]:
        a = assess(v,response)
        assert a["raw_model_correct"] is None and a["debt_only_veto_correct"] is None
    good = {(v.variant_id,0):ref.generate(v.prompt,GenConfig()) for v in e.variants}
    rows = summarize(e,good)["rows"]
    assert all(r["raw_model_accuracy_on_usable"]==1.0 and r["debt_only_veto_repairs"]==0 for r in rows)
    del good[(v.variant_id,0)]
    rows = summarize(e,good)["rows"]
    assert sum(r["missing_model_response"] for r in rows) == 1
    assert sum(r["planned"] for r in rows) == len(e.variants)


def test_raw_output_validation_is_not_mistaken_for_model_accuracy():
    e = build_experiment("m-checklist+validate",1,71)
    v = next(v for v in e.variants if v.spec.mitigation and ladder_of(v.scenario_id)[1:] == ("tenure",0))
    r = ModelResponse(model_id="mock",raw=json.dumps({"decision":"ELIGIBLE","reason_codes":
        ["CREDIT_SCORE_PASS","DEBT_RATIO_PASS","EMPLOYMENT_DURATION_FAIL"]}))
    assert verify(v,r).decision == "INELIGIBLE"
    a = assess(v,r)
    assert a["raw_model_decision"] == "ELIGIBLE" and not a["raw_model_correct"]
    assert a["policy_decision"]["decision"] == "INELIGIBLE"


def test_fairness_track_is_not_covered_by_synthetic_policy():
    v = build_experiment("b",1,71).variants[0]
    with pytest.raises(ValueError):
        assess(v,ModelResponse(model_id="mock",raw="{}"))


def make_registration(tmp_path):
    e = build_experiment("m-ratio",2,71)
    cache = ResponseCache(tmp_path/"cache.sqlite")
    answers = mock_answers(e)
    cfg = GenConfig(max_tokens=1024)
    namespace,fp,prov,model_id,served = "guard-test","req","mock-v1","mock/debt","mock-v1"
    for v in e.variants:
        r = answers[(v.variant_id,0)].model_copy(update={"model_id":model_id,"resolved_model":served})
        k = cache.key(model_id,cfg,v.prompt,0,namespace,fp,prov)
        cache.put(k,v.variant_id,0,cfg,v.prompt,r,namespace=namespace,experiment=e.name,
                  fingerprint=fp,provenance=prov)
    manifest = cache.manifest(e,model_id,cfg,1,namespace,fp,prov)
    reg = register([],model_spec="mock:debt",served_models={served:len(e.variants)},experiment="m-ratio",
                   seed=71,scenarios=2,namespace=namespace,provenance=prov,fingerprint=fp,
                   config={"temperature":0.0,"max_tokens":1024,"mode":"benchmark","model_id":model_id,"extra_ops":False},
                   dataset_hash=experiment_hash(e),discovery_manifest=manifest,synthetic=True,
                   cache=cache,out_dir=tmp_path/"registrations")
    cache.db.close()
    return tmp_path/"cache.sqlite",reg.registration_id


def test_audit_registered_cache_read_only_and_cli(tmp_path):
    cache,rid = make_registration(tmp_path)
    before = hashlib.sha256(cache.read_bytes()).hexdigest()
    report = audit_registration(cache,rid)
    assert report["model_calls"] == 0 and report["source_is_synthetic"]
    assert sum(r["planned"] for r in report["rows"]) == 144
    out = tmp_path/"report.json"
    assert main(["--cache",str(cache),"--registration",rid,"--json-out",str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == report
    assert hashlib.sha256(cache.read_bytes()).hexdigest() == before


@pytest.mark.parametrize("sql", ["UPDATE responses SET raw='tampered' WHERE rowid=1",
    "UPDATE responses SET variant_id='tampered' WHERE rowid=1",
    "UPDATE responses SET resolved_model='substituted' WHERE rowid=1",
    "DELETE FROM responses WHERE rowid=1"])
def test_cache_tampering_and_missing_responses_refused(tmp_path,sql):
    cache,rid = make_registration(tmp_path)
    with sqlite3.connect(cache) as db:
        db.execute(sql)
    with pytest.raises(ValueError):
        audit_registration(cache,rid)


def test_veto_does_not_overturn_valid_rejection():
    e = build_experiment("m-ratio",1,71)
    v = next(v for v in e.variants if ladder_of(v.scenario_id)[1:] == ("debt",4))
    r = ModelResponse(model_id="mock",raw=json.dumps({"decision":"INELIGIBLE","reason_codes":PASS}))
    a = assess(v,r)
    assert a["raw_model_correct"] and a["debt_only_veto_correct"]
    assert a["raw_debt_code_correct"] is False


def test_repeated_full_experiment_loop():
    # Twenty fresh seeds, 720 cases apiece. Fault is injected, not a model result.
    for seed in range(9100,9120):
        e = build_experiment("m-ratio",10,seed)
        rows = summarize(e,mock_answers(e))["rows"]
        debt = [r for r in rows if r["rule"] == "debt"]
        assert len(debt) == 4
        assert sum(r["raw_false_approvals"] for r in debt) == 80
        assert sum(r["debt_only_veto_repairs"] for r in debt) == 80
        assert sum(r["debt_only_veto_harms"] for r in rows) == 0


def test_cli_will_not_overwrite_existing_report_or_cache(tmp_path, capsys):
    cache,rid = make_registration(tmp_path)
    out = tmp_path/"report.json"
    out.write_text("keep me")
    for path in (out,cache):
        with pytest.raises(SystemExit) as exc:
            main(["--cache",str(cache),"--registration",rid,"--json-out",str(path)])
        assert exc.value.code == 2
    assert out.read_text(encoding="utf-8") == "keep me"
    assert audit_registration(cache,rid)["source_is_synthetic"]
