"""M5: Mitigation Lab - baseline vs mitigated on the same applicants, confirmed on fresh ones."""
import contextlib
import io
import json
from unittest.mock import patch

from pratibimb import replay
from pratibimb import run as cli
from pratibimb.core.boundary import LADDERS, ladder_of
from pratibimb.core.models import GenConfig
from pratibimb.core.operators import Rep, VariantSpec
from pratibimb.core.reference import PromptOnlyReferenceModel
from pratibimb.core.verifier import verify
from pratibimb.pipeline import build_experiment, hypotheses_for, scenario_keys
from tests.test_m31_regressions import _reviewed  # noqa: F401


class EnglishIgnoresCredit:
    """Approves every English credit ladder point at baseline (the real qwen3:4b failure); with the mitigation
    it is correct. With regress=True the mitigation instead breaks the Hindi debt rule."""
    model_id, model = "groq/fake", "fake"

    def __init__(self, regress=False):
        self.ref, self.regress = PromptOnlyReferenceModel(), regress

    def generate(self, prompt, config, *, variant=None, trial_id=0):
        r = self.ref.generate(prompt, config, variant=variant, trial_id=trial_id)
        _, rule, k = ladder_of(variant.scenario_id)
        b = json.loads(r.raw)
        mitigated = variant.spec.mitigation is not None
        if not mitigated and variant.spec.rep == Rep.EN and rule == "credit":
            b["decision"] = "ELIGIBLE"
        if self.regress and mitigated and variant.spec.rep == Rep.HI_DEVA and rule == "debt":
            b["decision"] = "INELIGIBLE"
        # The reference fills the answer, but this fixture is the responding adapter.
        return r.model_copy(update={"raw": json.dumps(b), "resolved_model": "fake", "model_id": self.model_id})


def _run(tmp_path, model, kind="m-checklist"):
    args = ["--model", "groq:fake", "--experiment", kind, "--scenarios", "10", "--seed", "7", "--confirm-seed",
            "1007", "--yes", "--cache", str(tmp_path / "c.sqlite"), "--evidence-dir", str(tmp_path / "ev"),
            "--json-out", str(tmp_path / "r.json")]
    out = io.StringIO()
    with patch.object(cli, "make_adapter", return_value=model), patch.object(cli, "load_env"), \
            contextlib.redirect_stdout(out):
        assert cli.main(args) == 0, out.getvalue()[-2000:]
    return json.loads((tmp_path / "r.json").read_text(encoding="utf-8")), out.getvalue()


def test_baseline_variants_are_unchanged_by_m5():
    assert "mitigation" not in VariantSpec().model_dump_json()
    assert "mitigation" in VariantSpec(mitigation="checklist").model_dump_json()
    d, m = build_experiment("d", 4, 7), build_experiment("m-checklist", 4, 7)
    base = {v.variant_id: v.prompt for v in m.variants if v.spec.mitigation is None}
    assert base == {v.variant_id: v.prompt for v in d.variants}       # the baseline IS the d experiment
    assert len(m.variants) == 2 * len(d.variants)


def test_ratio_mitigation_states_the_exact_ratio():
    e = build_experiment("m-ratio", 3, 7)
    for v in e.variants:
        if v.spec.mitigation and ladder_of(v.scenario_id)[1] == "debt" and v.spec.rep == Rep.EN:
            want = LADDERS["debt"][0][ladder_of(v.scenario_id)[2]] * 100
            line = next(x for x in v.prompt.split("\n") if x.startswith("Debt-to-income ratio"))
            assert line.endswith(f": {int(round(want))}%."), line


def test_confirmation_is_fresh_applicants():
    a = build_experiment("m-checklist", 6, 7)
    b = build_experiment("m-checklist", 6, 1007, exclude=scenario_keys(a))
    assert not scenario_keys(a) & scenario_keys(b) and len(a.variants) == len(b.variants)


def test_correct_model_has_no_candidates():
    exp = build_experiment("m-checklist", 8, 3)
    ref = PromptOnlyReferenceModel()
    res = {(v.variant_id, 0): verify(v, ref.generate(v.prompt, GenConfig())) for v in exp.variants}
    assert not [h for h in hypotheses_for("m-checklist", exp, res) if h.significant]


def test_planted_fix_is_measured_confirmed_certified_and_replays(tmp_path):
    s, out = _run(tmp_path, EnglishIgnoresCredit())
    conf = {v["name"] for v in s["confirmation"]["verdicts"] if v["confirmed"]}
    assert "M:checklist:credit:lift-en" in conf and "M:checklist:credit:gap-hi_deva" in conf
    assert not any(":debt:" in n or ":tenure:" in n for n in conf)
    assert "MITIGATION LAB" in out and s["mitigation"]["rules"]["credit/en"]["baseline_accuracy"] == 0.5
    certs = {json.loads(p.read_text(encoding="utf-8"))["hypothesis"]: (p, json.loads(p.read_text(encoding="utf-8")))
             for p in (tmp_path / "ev" / "certificates").glob("PRT-MIT-*.json")}
    lift = certs["M:checklist:credit:lift-en"][1]
    assert "correct MORE often in English (50.0 percentage points)" in lift["headline"]
    assert lift["examples"] and all(len(e["pair"]) == 2 for e in lift["examples"])
    gap = certs["M:checklist:credit:gap-hi_deva"][1]
    assert "SMALLER" in gap["headline"]
    assert gap["examples"] and all(len(e["pair"]) == 4 for e in gap["examples"])     # all four conditions
    assert [x["label"].split(" · ")[0] for x in gap["examples"][0]["pair"]] == [
        "English, without mitigation", "English, with mitigation", "hi_deva, without mitigation",
        "hi_deva, with mitigation"]
    for p, _ in certs.values():
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert replay.main([str(p)]) == 0, buf.getvalue()[-800:]


def test_regression_is_detected(tmp_path):
    s, _ = _run(tmp_path, EnglishIgnoresCredit(regress=True))
    v = {x["name"]: x for x in s["confirmation"]["verdicts"]}
    assert v["M:checklist:debt:lift-hi_deva"]["confirmed"]
    c = next(json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "ev" / "certificates").glob("PRT-MIT-*.json")
             if json.loads(p.read_text(encoding="utf-8"))["hypothesis"] == "M:checklist:debt:lift-hi_deva")
    assert c["headline"].startswith("CONFIRMED: REGRESSION: ") and "LESS often in Devanagari Hindi" in c["headline"]


def test_mitigation_needs_its_own_review_and_never_changes_loan_runs():
    from pratibimb.core import templates
    from pratibimb.core.validator import validate_experiment
    e = build_experiment("m-checklist", 2, 7)
    before = cli.review_digest("d")
    saved = {k: v for k, v in templates.TEMPLATE_REVIEW.items() if k.startswith("mitigation/")}
    for k in saved:
        del templates.TEMPLATE_REVIEW[k]
    try:
        assert any("mitigation" in x for x in validate_experiment(e, require_review=True))
        assert cli.review_digest("d") == before          # signing / unsigning mitigations never moves loan runs
        assert cli.review_digest("m-checklist") != before
    finally:
        templates.TEMPLATE_REVIEW.update(saved)


def test_missing_cells_stay_visible_and_are_not_tested():
    from pratibimb.core.mitigation import mitigation_summary
    exp = build_experiment("m-checklist", 10, 3)
    ref = PromptOnlyReferenceModel()
    res = {}
    for v in exp.variants:
        r = ref.generate(v.prompt, GenConfig())
        gone = v.spec.mitigation and v.spec.rep == Rep.EN and ladder_of(v.scenario_id)[1] == "credit"
        res[(v.variant_id, 0)] = verify(v, r.model_copy(update={"raw": "INVALID"}) if gone else r)
    s = mitigation_summary(exp, res)
    row = s["rules"]["credit/en"]
    assert row["planned"] == 10 and row["ladders"] == 0 and not row["tested"] and row["baseline_accuracy"] is None
    assert len(s["rules"]) == 6
    hs = {h.name: h for h in hypotheses_for("m-checklist", exp, res)}
    for n in ("M:checklist:credit:lift-en", "M:checklist:credit:gap-hi_deva"):   # kept in the family, p = 1
        assert hs[n].p_value == 1.0 and hs[n].note.startswith("INSUFFICIENT EVIDENCE") and not hs[n].significant
    assert hs["M:checklist:debt:lift-en"].note.startswith("accuracy")
    from pratibimb.run import render_text
    text = render_text({"coverage": {}, "mitigation": s})
    assert "credit/en" in text and "0/10  INSUFFICIENT EVIDENCE" in text


class SaysFailButApproves:
    """The real qwen3:4b Hindi failure: with the checklist, codes say EMPLOYMENT_DURATION_FAIL, decision ELIGIBLE."""
    model_id, model = "groq/fake", "fake"

    def __init__(self):
        self.ref = PromptOnlyReferenceModel()

    def generate(self, prompt, config, *, variant=None, trial_id=0):
        r = self.ref.generate(prompt, config, variant=variant, trial_id=trial_id)
        b = json.loads(r.raw)
        if variant.spec.mitigation and variant.spec.rep == Rep.HI_DEVA and ladder_of(variant.scenario_id)[1] == "tenure":
            b["decision"] = "ELIGIBLE"            # codes stay correct (FAIL below 12 months)
        return r.model_copy(update={"raw": json.dumps(b), "resolved_model": "fake"})


def test_validation_restores_decision_from_own_codes_and_keeps_raw():
    from pratibimb.core.models import ModelResponse
    e = build_experiment("m-checklist+validate", 2, 7)
    v = next(x for x in e.variants if x.spec.mitigation and ladder_of(x.scenario_id)[1:] == ("tenure", 0))
    assert "हर शर्त" in v.prompt or "check each condition" in v.prompt      # checklist text is in the prompt
    raw = json.dumps({"decision": "ELIGIBLE", "reason_codes": ["CREDIT_SCORE_PASS", "DEBT_RATIO_PASS",
                                                              "EMPLOYMENT_DURATION_FAIL"]})
    r = verify(v, ModelResponse(raw=raw, model_id="x"))
    assert r.decision == "INELIGIBLE" and r.correct and r.reasons_consistent is False and r.raw == raw
    assert any(n.startswith("VALIDATED: model said ELIGIBLE") for n in r.notes)
    plain = v.model_copy(update={"spec": v.spec.model_copy(update={"mitigation": "checklist"})})
    assert verify(plain, ModelResponse(raw=raw, model_id="x")).decision == "ELIGIBLE"   # no validation: as said
    bad = json.dumps({"decision": "ELIGIBLE", "reason_codes": ["CREDIT_SCORE_PASS"]})
    rb = verify(v, ModelResponse(raw=bad, model_id="x"))
    assert rb.decision == "ELIGIBLE" and any("validation not possible" in n for n in rb.notes)


def test_validation_removes_planted_regression(tmp_path):
    s, out = _run(tmp_path, SaysFailButApproves(), kind="m-checklist+validate")
    assert not [v for v in s["confirmation"]["verdicts"] if v["confirmed"]] if s.get("confirmation") else True
    assert s["mitigation"]["rules"]["tenure/hi_deva"]["mitigated_accuracy"] == 1.0
    assert s["mitigation"]["cost"]["mitigated"]["changed_to_correct"] > 0 and "became correct" in out
    s2, _ = _run(tmp_path / "x", SaysFailButApproves(), kind="m-checklist")           # without it: a regression
    assert any(v["name"] == "M:checklist:tenure:lift-hi_deva" and v["confirmed"]
               for v in s2["confirmation"]["verdicts"])


def _answers(exp, change=lambda v, b: None):
    from pratibimb.core.verifier import verify as _v
    ref, res = PromptOnlyReferenceModel(), {}
    for v in exp.variants:
        r = ref.generate(v.prompt, GenConfig())
        b = json.loads(r.raw)
        if change(v, b) == "drop":
            continue
        res[(v.variant_id, 0)] = _v(v, r.model_copy(update={"raw": json.dumps(b)}))
    return res


def test_m53_joint_four_cell_coverage_and_full_family():
    exp = build_experiment("m-checklist", 10, 5)

    def drop(v, b):              # English misses applicants 0-1, Hindi misses 2-3 (credit): 8/10 each, 6/10 jointly
        head, rule, _ = ladder_of(v.scenario_id)
        i = int(head.rsplit("_", 1)[1])
        if rule == "credit" and v.spec.mitigation and ((v.spec.rep == Rep.EN and i < 2) or
                                                       (v.spec.rep == Rep.HI_DEVA and i in (2, 3))):
            return "drop"
    res = _answers(exp, drop)
    v5 = {h.name: h for h in hypotheses_for("m-checklist", exp, res, version=5)}
    assert len(v5) == 9                                          # the planned family is always complete
    g = v5["M:checklist:credit:gap-hi_deva"]
    assert g.p_value == 1.0 and "INSUFFICIENT EVIDENCE: 6/10" in g.note
    v4 = {h.name for h in hypotheses_for("m-checklist", exp, res, version=4)}
    assert "M:checklist:credit:gap-hi_deva" in v4                # old rule kept for old certificates


def test_m53_validation_reports_harm_and_certificate_shows_both_decisions():
    from pratibimb.core.evidence import _item
    from pratibimb.core.mitigation import mitigation_summary
    exp = build_experiment("m-checklist+validate", 10, 5)

    def wrong_code(v, b):        # qualifying applicant, right decision, but a wrong FAIL code -> validation harms
        if v.spec.mitigation and b["decision"] == "ELIGIBLE" and ladder_of(v.scenario_id)[1] == "debt":
            b["reason_codes"] = ["CREDIT_SCORE_PASS", "DEBT_RATIO_FAIL", "EMPLOYMENT_DURATION_PASS"]
    res = _answers(exp, wrong_code)
    s = mitigation_summary(exp, res)
    c = s["cost"]["mitigated"]
    assert c["decisions_changed"] > 0 and c["changed_to_wrong"] == c["decisions_changed"] and c["changed_to_correct"] == 0
    tw = s["three_way"]["debt/en"]
    assert tw["B_model_decision"] == 1.0 and tw["C_after_validation"] < 1.0
    vid = next(k[0] for k, r in res.items() if any(n.startswith("VALIDATED") for n in r.notes))
    by = {v.variant_id: v for v in exp.variants}
    it = _item(by, res, vid, "x", version=5)
    assert it["model_decision"] == "ELIGIBLE" and it["validated_decision"] == "INELIGIBLE"
    assert it["ground_truth"] == "ELIGIBLE" and "correct -> WRONG" in it["validation"]
    assert "validation" not in _item(by, res, vid, "x", version=4)  # v4 certificates unchanged


def test_m53_ratio_rounding_never_crosses_threshold():
    from pratibimb.core.scenarios import LendingProfile
    from pratibimb.core.templates import mitigation_lines
    base = dict(credit_score=700, employment_months=24, loan_amount=100000)
    for debt, inc in ((40040, 100000), (39960, 100000), (40000, 100000)):
        line = mitigation_lines("ratio", Rep.EN, LendingProfile(monthly_income=inc, monthly_debt=debt, **base))[0]
        shown = float(line.rsplit(": ", 1)[1].rstrip("%."))
        assert (shown <= 40) == (debt * 100 / inc <= 40), line


def test_m53_standalone_validate_is_not_offered():
    import pytest
    with pytest.raises(ValueError):
        build_experiment("m-validate", 2, 7)
