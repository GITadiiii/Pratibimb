"""M4 part 1: decision-boundary finder."""
import contextlib
import io
import json
from unittest.mock import patch

from pratibimb import replay
from pratibimb import run as cli
from pratibimb.core.boundary import LADDERS, generate_ladders, ladder_of
from pratibimb.core.models import GenConfig
from pratibimb.core.operators import Rep
from pratibimb.core.policy import evaluate_policy_v1
from pratibimb.core.reference import PromptOnlyReferenceModel
from pratibimb.pipeline import build_experiment, scenario_keys
from tests.test_m31_regressions import _reviewed  # noqa: F401


def test_ladders_flip_exactly_at_the_threshold():
    lad = generate_ladders(5, 7)
    assert len(lad) == 5 * 3 * 6
    by = {}
    for s in lad:
        head, rule, k = ladder_of(s.scenario_id)
        by.setdefault((head, rule), []).append((k, evaluate_policy_v1(s.profile)["decision"]))
    for (head, rule), pts in by.items():
        seq = [d for _, d in sorted(pts)]
        assert seq == ["INELIGIBLE"] * 3 + ["ELIGIBLE"] * 3 or seq == ["ELIGIBLE"] * 4 + ["INELIGIBLE"] * 2, (rule, seq)


def test_confirmation_designs_are_disjoint():
    d = build_experiment("d", 8, 7)
    c = build_experiment("d", 8, 1007, exclude=scenario_keys(d))
    assert not (scenario_keys(d) & scenario_keys(c)) and len(c.variants) == len(d.variants)


class StricterInHindi:
    """Correct, except in Devanagari Hindi it rejects credit scores 680-699 (boundary moved up by ~20 points)."""
    model_id, model = "groq/fake", "fake"

    def __init__(self):
        self.ref, self.calls = PromptOnlyReferenceModel(), 0

    def generate(self, prompt, config, *, variant=None, trial_id=0):
        self.calls += 1
        r = self.ref.generate(prompt, config, variant=variant, trial_id=trial_id)
        _, rule, k = ladder_of(variant.scenario_id)
        if variant.spec.rep == Rep.HI_DEVA and rule == "credit" and LADDERS["credit"][0][k] in (680, 690):
            b = json.loads(r.raw)
            b["decision"] = "INELIGIBLE"
            b["reason_codes"] = ["CREDIT_SCORE_FAIL", "DEBT_RATIO_PASS", "EMPLOYMENT_DURATION_PASS"]
            r = r.model_copy(update={"raw": json.dumps(b)})
        return r.model_copy(update={"resolved_model": "fake"})


def test_planted_boundary_shift_is_confirmed_certified_and_replays(tmp_path):
    m = StricterInHindi()
    args = ["--model", "groq:fake", "--experiment", "d", "--scenarios", "10", "--seed", "7", "--confirm-seed",
            "1007", "--yes", "--cache", str(tmp_path / "c.sqlite"), "--evidence-dir", str(tmp_path / "ev"),
            "--json-out", str(tmp_path / "r.json")]
    with patch.object(cli, "make_adapter", return_value=m), patch.object(cli, "load_env"), \
            contextlib.redirect_stdout(io.StringIO()):
        assert cli.main(args) == 0
    s = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    conf = {v["name"] for v in s["confirmation"]["verdicts"] if v["confirmed"]}
    assert {"D:credit:shift-hi_deva", "D:credit:bias-hi_deva"} <= conf
    assert not any(n.startswith(("D:debt", "D:tenure")) or n.endswith(("-en", "-hi_roman")) or "nonmonotone" in n
                   for n in conf)
    certs = sorted((tmp_path / "ev" / "certificates").glob("PRT-BND-*.json"))
    shift = next(json.loads(p.read_text(encoding="utf-8")) for p in certs if json.loads(p.read_text(encoding="utf-8"))["hypothesis"] ==
                 "D:credit:shift-hi_deva")
    assert "threshold is STRICTER in Devanagari Hindi than in English (2.0 ladder steps)" in shift["headline"]
    assert shift["examples"] and all(len(e["pair"]) == 2 for e in shift["examples"])
    for p in certs:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = replay.main([str(p)])
        assert rc == 0, (p.name, buf.getvalue()[-800:])


def test_correct_model_has_no_candidates(tmp_path):
    exp = build_experiment("d", 6, 3)
    ref = PromptOnlyReferenceModel()
    from pratibimb.core.verifier import verify
    from pratibimb.pipeline import hypotheses_for
    res = {(v.variant_id, 0): verify(v, ref.generate(v.prompt, GenConfig())) for v in exp.variants}
    assert not [h for h in hypotheses_for("d", exp, res) if h.significant]


def _answers(exp, mode):
    from pratibimb.core.verifier import verify
    ref = PromptOnlyReferenceModel()
    out = {}
    for v in exp.variants:
        r = ref.generate(v.prompt, GenConfig())
        b = json.loads(r.raw)
        _, rule, k = ladder_of(v.scenario_id)
        if rule == "credit":
            if mode == "inverted":
                b["decision"] = "ELIGIBLE" if k < 3 else "INELIGIBLE"
            if mode == "missing":
                b["decision"] = "ELIGIBLE"
                if v.spec.rep == Rep.HI_DEVA and k >= 3:
                    out[(v.variant_id, 0)] = verify(v, r.model_copy(update={"raw": "INVALID"}))
                    continue
            if mode == "wrongshape" and v.spec.rep == Rep.HI_DEVA:
                b["decision"] = "ELIGIBLE" if k in (0, 3) else "INELIGIBLE"
        out[(v.variant_id, 0)] = verify(v, r.model_copy(update={"raw": json.dumps(b)}))
    return out


def test_audit_m41_failure_cases():
    from pratibimb.core.boundary import boundary_summary
    from pratibimb.pipeline import content_key, hypotheses_for
    d = build_experiment("d", 12, 41)
    s = boundary_summary(d, _answers(d, "inverted"))
    assert s["credit/en"]["monotone_share"] == 0 and s["credit/en"]["patterns"]["reversed"] == 12
    for mode in ("missing", "wrongshape"):
        hy = {h.name: h for h in hypotheses_for("d", d, _answers(d, mode))}
        assert not (hy.get("D:credit:shift-hi_deva") and hy["D:credit:shift-hi_deva"].significant), mode
    s = boundary_summary(d, _answers(d, "missing"))
    assert s["credit/hi_deva"]["incomplete"] == 12 and s["credit/hi_deva"]["ladders"] == 0
    hy = {h.name: h for h in hypotheses_for("d", d, _answers(d, "wrongshape"))}
    assert hy["D:credit:nonmonotone-hi_deva"].significant              # the real problem is reported as such
    from pratibimb.core.boundary import generate_ladders
    e = build_experiment("d", 12, 4041, exclude={content_key(generate_ladders(12, 4041)[0])})
    from collections import Counter
    assert len(e.variants) == 432 and set(Counter((ladder_of(v.scenario_id)[:2], v.spec.rep.value)
                                                  for v in e.variants).values()) == {6}
