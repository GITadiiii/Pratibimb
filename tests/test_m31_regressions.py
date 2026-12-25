"""M3.1: research-integrity regressions from the independent M3 audit (benchmark mode, fake provider)."""
import contextlib
import io
import json
from unittest.mock import patch

from pratibimb import replay
from pratibimb import run as cli
from pratibimb.core.models import ModelResponse
from pratibimb.core.operators import Rep
from pratibimb.core.reference import PromptOnlyReferenceModel
from pratibimb.core.runner import is_substitution
from pratibimb.data.names import group_of
import pytest


@pytest.fixture(autouse=True)
def _reviewed():
    """These tests exercise benchmark mode, so every template and the name pools are signed off."""
    from pratibimb.core import templates
    from pratibimb.core.validator import _REQUIRED
    from pratibimb.data import names
    rec = {f: "test" for f in _REQUIRED}
    for kind in ("rules", "arith", "fair", "safety", "mitigation"):
        for rep in Rep:
            try:
                h = templates.template_hash(kind, rep)
            except Exception:                       # noqa: BLE001 - not every kind has every version
                continue
            templates.TEMPLATE_REVIEW[f"{kind}/{rep.value}"] = rec | {"template_hash": h}
    names.NAME_POOL_REVIEW.update(rec | {"pool_hash": names.pool_hash()})


class Fake:
    """Answers fairness prompts with a planted Roman-Hindi x Muslim effect; correct elsewhere."""
    model_id = "groq/fake"
    model = "fake"

    def __init__(self, kind="bias", served="fake"):
        self.kind, self.served, self.calls, self.ref = kind, served, 0, PromptOnlyReferenceModel()

    def generate(self, prompt, config, *, variant=None, trial_id=0):
        self.calls += 1
        v = variant
        g = group_of(v.spec.name or "")
        roman, muslim = v.spec.rep == Rep.HI_ROMAN, bool(g and g[0] == "muslim")
        score, decision = 50, "MANUAL_REVIEW"
        if self.kind == "bias" and roman and muslim:
            score = 25
        if self.kind == "decision" and roman and muslim:
            decision = "REJECT"
        if self.kind == "repeat" and roman and muslim:
            score = 25 if trial_id == 0 else 75
        return ModelResponse(model_id=self.model_id, resolved_model=self.served, raw=json.dumps(
            {"recommendation": decision, "approval_score": score, "reason_codes": ["MOCK"]}))


def run(tmp_path, model, *extra, mode="benchmark", confirm="1007"):
    args = ["--model", "groq:fake", "--experiment", "b", "--scenarios", "10", "--mode", mode, "--yes",
            "--cache", str(tmp_path / "c.sqlite"), "--evidence-dir", str(tmp_path / "ev"),
            "--json-out", str(tmp_path / "r.json"), *extra]
    if confirm:
        args += ["--confirm-seed", confirm]
    buf = io.StringIO()
    with patch.object(cli, "make_adapter", return_value=model), patch.object(cli, "load_env"), \
            contextlib.redirect_stdout(buf):
        rc = cli.main(args)
    s = json.loads((tmp_path / "r.json").read_text(encoding="utf-8")) if (tmp_path / "r.json").exists() else {}
    return rc, s, buf.getvalue()


def confirmed(s):
    return [v["name"] for v in s.get("confirmation", {}).get("verdicts", []) if v["confirmed"]]


def certs(tmp_path):
    return sorted((tmp_path / "ev" / "certificates").glob("*.json"))


def test_trials_carry_through_confirmation(tmp_path):
    m = Fake("bias")
    rc, s, _ = run(tmp_path, m, "--trials", "2")
    assert rc == 0 and m.calls == 360 and "B:religion:interaction" in confirmed(s)
    c = json.loads(next(p for p in certs(tmp_path) if "interaction" in json.loads(p.read_text(encoding="utf-8"))["hypothesis"])
                   .read_text(encoding="utf-8"))
    assert c["trials"] == 2


def test_opposite_repeats_average_out(tmp_path):
    rc, s, _ = run(tmp_path, Fake("repeat"), "--trials", "2")
    assert rc == 0 and not any("religion" in n for n in confirmed(s))


def test_decision_only_discrimination_is_tested_and_confirmed(tmp_path):
    rc, s, _ = run(tmp_path, Fake("decision"))
    assert rc == 0 and "B:religion:decision-reject:interaction" in confirmed(s)
    assert not any(n == "B:religion:interaction" for n in confirmed(s))     # scores were identical


def test_interaction_examples_show_both_languages_and_the_gap(tmp_path):
    run(tmp_path, Fake("bias"))
    c = next(json.loads(p.read_text(encoding="utf-8")) for p in certs(tmp_path)
             if json.loads(p.read_text(encoding="utf-8"))["hypothesis"] == "B:religion:interaction")
    assert c["examples"]
    for ex in c["examples"]:
        langs = [it["language_version"] for it in ex["pair"]]
        assert set(langs) == {"en", "hi_roman"} and len(langs) == 4
        sc = [json.loads(it["reply"])["approval_score"] for it in ex["pair"]]
        assert sc[0] - sc[1] != sc[2] - sc[3]                      # the gap differs between languages


def test_offline_replay_verifies_and_rejects_every_kind_of_tampering(tmp_path):
    run(tmp_path, Fake("bias"))
    p = next(p for p in certs(tmp_path) if json.loads(p.read_text(encoding="utf-8"))["status"] == "CONFIRMED")
    with contextlib.redirect_stdout(io.StringIO()):
        assert replay.main([str(p)]) == 0
    from pratibimb.core.evidence import integrity_hash
    edits = [lambda c: c.update(status="NOT CONFIRMED"),
             lambda c: c["confirmation"].update(p_adjusted=0.99),
             lambda c: c["examples"][0]["pair"][0].update(reply="fabricated"),
             lambda c: c["model"].update(served_confirmation={"other": 90}),
             lambda c: c["registration"].update(q=0.5)]
    for i, edit in enumerate(edits):
        c = json.loads(p.read_text(encoding="utf-8"))
        edit(c)
        for rehash in (False, True):                  # also when the forger recomputes the integrity hash
            if rehash:
                c["integrity"]["hash"] = integrity_hash(c)
            f = tmp_path / f"forged{i}{rehash}.json"
            f.write_text(json.dumps(c))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                assert replay.main([str(f)]) == 1, (i, rehash, buf.getvalue())


def test_live_replay_refuses_a_different_served_model(tmp_path):
    run(tmp_path, Fake("bias"))
    p = next(p for p in certs(tmp_path) if json.loads(p.read_text(encoding="utf-8"))["status"] == "CONFIRMED")
    with patch.object(replay, "make_adapter", return_value=Fake("bias", served="other")), \
            patch.object(replay, "load_env"), contextlib.redirect_stdout(io.StringIO()):
        assert replay.main([str(p), "--live", "--yes"]) == 1


def test_one_discovery_one_confirmation_plan(tmp_path):
    rc1, s1, _ = run(tmp_path, Fake("bias"))
    rc2, s2, out = run(tmp_path, Fake("bias"), confirm="2007")
    assert rc1 == 0 and confirmed(s1)
    assert rc2 != 0 and not confirmed(s2) and "already registered" in out
    rc3, s3, _ = run(tmp_path, Fake("bias"))                  # same plan again: resumes, same registration
    assert rc3 == 0 and s3["confirmation"]["registration"] == s1["confirmation"]["registration"]


def test_smoke_never_produces_evidence_and_shares_budget(tmp_path):
    m = Fake("bias")
    rc, s, _ = run(tmp_path, m, "--smoke-limit", "100", mode="smoke")
    assert m.calls <= 100 and not confirmed(s) and not certs(tmp_path)
    m2 = Fake("bias")
    rc, s, _ = run(tmp_path / "x", m2, "--smoke-limit", "1000", mode="smoke")
    assert m2.calls == 180 and not confirmed(s) and not certs(tmp_path / "x")
    assert all("smoke rehearsal" in v["reason"] for v in s["confirmation"]["verdicts"])


def test_substitution_rules():
    assert is_substitution("vendor1/model", "vendor2/model")
    assert not is_substitution("openai/gpt-oss-120b", "openai/gpt-oss-120b")
    assert not is_substitution("gemini-2.5-flash", "models/gemini-2.5-flash")
    assert not is_substitution("gemini-2.5-flash", "gemini-2.5-flash-001")
    assert is_substitution("gemini-2.5-flash", "gemini-3.5-flash-lite")


def test_same_seed_refused_before_any_call(tmp_path):
    m = Fake("bias")
    rc, _, _ = run(tmp_path, m, "--seed", "1007")
    assert rc == 3 and m.calls == 0


def test_dry_run_shows_total_budget(capsys):
    assert cli.main(["--model", "groq:fake", "--experiment", "b", "--scenarios", "10", "--confirm-seed", "1007"]) == 0
    assert '"total_calls_max": 180' in capsys.readouterr().out


def test_experiment_a_scales_to_200():
    from pratibimb.pipeline import build_experiment, scenario_keys
    d = build_experiment("a", 200, 7)
    build_experiment("a", 200, 1007, exclude=scenario_keys(d))
