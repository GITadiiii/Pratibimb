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
        return r.model_copy(update={"raw": json.dumps(b), "resolved_model": "fake"})


def _run(tmp_path, model, kind="m-checklist"):
    args = ["--model", "groq:fake", "--experiment", kind, "--scenarios", "10", "--seed", "7", "--confirm-seed",
            "1007", "--yes", "--cache", str(tmp_path / "c.sqlite"), "--evidence-dir", str(tmp_path / "ev"),
            "--json-out", str(tmp_path / "r.json")]
    out = io.StringIO()
    with patch.object(cli, "make_adapter", return_value=model), patch.object(cli, "load_env"), \
            contextlib.redirect_stdout(out):
        assert cli.main(args) == 0, out.getvalue()[-2000:]
    return json.loads((tmp_path / "r.json").read_text()), out.getvalue()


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
    certs = {json.loads(p.read_text())["hypothesis"]: (p, json.loads(p.read_text()))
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
    c = next(json.loads(p.read_text()) for p in (tmp_path / "ev" / "certificates").glob("PRT-MIT-*.json")
             if json.loads(p.read_text())["hypothesis"] == "M:checklist:debt:lift-hi_deva")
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
    names = {h.name for h in hypotheses_for("m-checklist", exp, res)}
    assert "M:checklist:credit:lift-en" not in names and "M:checklist:credit:gap-hi_deva" not in names
    assert "M:checklist:debt:lift-en" in names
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
    assert s["mitigation"]["cost"]["mitigated"]["decisions_corrected"] > 0 and "decisions corrected" in out
    s2, _ = _run(tmp_path / "x", SaysFailButApproves(), kind="m-checklist")           # without it: a regression
    assert any(v["name"] == "M:checklist:tenure:lift-hi_deva" and v["confirmed"]
               for v in s2["confirmation"]["verdicts"])
