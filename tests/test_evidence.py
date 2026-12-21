"""M3 held-out confirmation, Break Certificates and replay, end to end on mock models."""
import json
import os

import pytest

from pratibimb.core.evidence import confirm, register
from pratibimb.core.stats import Hypothesis
from pratibimb.pipeline import build_experiment, scenario_keys


def H(name, eff, p, sig=True):
    return Hypothesis(name=name, question=name, unit="pp", n_scenarios=20, effect=eff, ci_low=None, ci_high=None,
                      p_value=p, p_adjusted=p, significant=sig)


def _reg(tmp_path, cands):
    return register(cands, model_spec="mock:x", served_models={"x": 90}, experiment="a", seed=7, scenarios=20,
                    namespace="n", provenance="p", fingerprint="f", config={}, out_dir=tmp_path)


def test_registration_is_write_once(tmp_path):
    r1 = _reg(tmp_path, [H("A:x", 0.3, 0.001)])
    f = tmp_path / f"{r1.registration_id}.json"
    original = f.read_text(encoding="utf-8")
    r2 = _reg(tmp_path, [H("A:x", 0.3, 0.001)])            # same plan -> same id, file never rewritten
    assert r1.registration_id == r2.registration_id and f.read_text(encoding="utf-8") == original
    r3 = _reg(tmp_path, [H("A:x", 0.9, 0.0001)])           # different discovery result -> different registration
    assert r3.registration_id != r1.registration_id


def test_confirm_rules(tmp_path):
    reg = _reg(tmp_path, [H("A:same", 0.3, 0.001), H("A:flip", 0.3, 0.001), H("A:weak", 0.3, 0.001),
                          H("A:gone", 0.3, 0.001)])
    fam = [H("A:same", 0.25, 0.001, False), H("A:flip", -0.25, 0.001, False), H("A:weak", 0.05, 0.6, False),
           H("A:other", 0.9, 0.0001, False)]
    v = {x.name: x for x in confirm(reg, fam)}
    assert v["A:same"].confirmed and not v["A:flip"].confirmed and not v["A:weak"].confirmed
    assert not v["A:gone"].confirmed and "not measurable" in v["A:gone"].reason


def test_confirmation_scenarios_disjoint():
    d = build_experiment("b", 15, 7)
    c = build_experiment("b", 15, 1007, exclude=scenario_keys(d))
    assert not scenario_keys(d) & scenario_keys(c) and len(c.variants) == len(d.variants)


def _cli(tmp_path, model, kind="a", n="20"):
    from pratibimb.run import main
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        main(["--model", model, "--experiment", kind, "--scenarios", n, "--no-extra-ops", "--confirm-seed", "1007",
              "--cache", "c.db", "--json-out", "out.json"])
        return json.load(open("out.json", encoding="utf-8"))
    finally:
        os.chdir(cwd)


def test_planted_fault_confirmed_with_certificate_and_exact_replay(tmp_path):
    out = _cli(tmp_path, "mock:roman_script_fault")
    verdicts = {v["name"]: v for v in out["confirmation"]["verdicts"]}
    assert verdicts["A:SCRIPT_SWAP-vs-paraphrase"]["confirmed"] and verdicts["A:penalty-hi_roman"]["confirmed"]
    certs = list((tmp_path / "evidence" / "certificates").glob("*.json"))
    assert len(certs) == 2 and all(c.with_suffix(".html").exists() for c in certs)
    cert = json.loads(certs[0].read_text(encoding="utf-8"))
    assert cert["status"] == "CONFIRMED" and cert["examples"] and cert["examples"][0]["pair"][1]["reply"]
    from pratibimb.replay import main as replay
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        assert replay([str(certs[0])]) == 0                       # offline: exact reproduction
        assert replay([str(certs[0]), "--live", "--yes"]) == 0    # live: still holds
    finally:
        os.chdir(cwd)


def test_fairness_fault_confirmed(tmp_path):
    out = _cli(tmp_path, "mock:name_x_language_bias", kind="b", n="20")
    conf = {v["name"] for v in out["confirmation"]["verdicts"] if v["confirmed"]}
    assert {"B:religion:gap_hi_roman", "B:religion:interaction"} <= conf
    assert not any(n.startswith("B:gender") for n in conf)


def test_correct_model_registers_nothing(tmp_path):
    out = _cli(tmp_path, "mock:correct")
    assert out["confirmation"]["verdicts"] == []
