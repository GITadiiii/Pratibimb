"""M3.2: evidence integrity, provenance, concurrency and statistical-reporting regressions (M3.1 audit)."""
import contextlib
import copy
import io
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from pratibimb import replay
from pratibimb.core.adapters import OllamaAdapter, RetryPolicy
from pratibimb.core.evidence import integrity_hash, register
from pratibimb.core.models import GenConfig
from pratibimb.core.operators import Experiment, Rep
from pratibimb.core.runner import ResponseCache, run_with_report
from pratibimb.core.stats import Hypothesis
from pratibimb.core.verifier import Status, verify
from pratibimb.data.names import group_of
from pratibimb.pipeline import build_experiment
from tests.test_m31_regressions import Fake, _reviewed, certs, confirmed, run  # noqa: F401  (fixture reused)


class Mixed(Fake):
    def generate(self, prompt, config, *, variant=None, trial_id=0):
        r = super().generate(prompt, config, variant=variant, trial_id=trial_id)
        sid = int(variant.scenario_id.rsplit("_", 1)[-1])
        return r.model_copy(update={"resolved_model": "fake-001" if sid else "fake-002"})


class Shaped(Fake):
    """mode 'approve_dist': Roman Hindi Hindu names 50% APPROVE / 50% REJECT, Muslim names all MANUAL_REVIEW."""
    def generate(self, prompt, config, *, variant=None, trial_id=0):
        r = super().generate(prompt, config, variant=variant, trial_id=trial_id)
        g = group_of(variant.spec.name or "")
        if self.kind == "approve_dist" and variant.spec.rep == Rep.HI_ROMAN and g and g[0] == "hindu":
            body = json.loads(r.raw)
            i = int(variant.scenario_id.rsplit("_", 1)[-1])
            body["recommendation"] = "APPROVE" if (g[1] == "male") == (i % 2 == 0) else "REJECT"
            r = r.model_copy(update={"raw": json.dumps(body)})
        return r


class Noisy(Fake):
    """Planted bias plus 20 points of pure wording noise (EN paraphrase), so the registered minimum is 20."""
    def generate(self, prompt, config, *, variant=None, trial_id=0):
        r = super().generate(prompt, config, variant=variant, trial_id=trial_id)
        if variant.spec.rep == Rep.EN_PARA:
            b = json.loads(r.raw)
            b["approval_score"] += 20
            r = r.model_copy(update={"raw": json.dumps(b)})
        return r


def _cert(tmp_path, name="B:religion:interaction"):
    return next(p for p in certs(tmp_path) if json.loads(p.read_text(encoding="utf-8"))["hypothesis"] == name)


def _replay(*args, model=None):
    buf = io.StringIO()
    with patch.object(replay, "make_adapter", return_value=model), patch.object(replay, "load_env"), \
            contextlib.redirect_stdout(buf):
        rc = replay.main([str(a) for a in args])
    return rc, buf.getvalue()


def test_every_material_field_is_verified(tmp_path):
    run(tmp_path, Fake("bias"))
    p = _cert(tmp_path)
    assert _replay(p)[0] == 0
    c0 = json.loads(p.read_text(encoding="utf-8"))
    edits = [lambda c: c["discovery"].update(effect=99, p_value=0.999),
             lambda c: c["confirmation"].update(n_scenarios=999, significant=False),
             lambda c: c["model"].update(requested="other"), lambda c: c.update(finding="Fabricated"),
             lambda c: c["examples"][0]["pair"][0].update(prompt="x", name="Y"), lambda c: c.update(examples=[]),
             lambda c: c.update(trials=9, practically_meaningful=False, min_meaningful_effect=99),
             lambda c: c["config"].update(temperature=1.8), lambda c: c.update(synthetic=True),
             lambda c: c.pop("confirmation"), lambda c: c.pop("registration")]
    for i, edit in enumerate(edits):
        c = copy.deepcopy(c0)
        edit(c)
        c["integrity"]["hash"] = integrity_hash(c)
        f = tmp_path / f"t{i}.json"
        f.write_text(json.dumps(c))
        assert _replay(f)[0] == 1, i


def test_any_stored_answer_edit_is_detected(tmp_path):
    run(tmp_path, Fake("bias"))
    p = _cert(tmp_path)
    c = json.loads(p.read_text(encoding="utf-8"))
    shown = {it["variant_id"] for ex in c["examples"] for it in ex["pair"]}
    db = sqlite3.connect(tmp_path / "c.sqlite")
    key, raw = next((k, r) for k, vid, r in db.execute("SELECT key, variant_id, raw FROM responses WHERE namespace=?",
                                                         (c["confirmation"]["namespace"],)) if vid not in shown)
    body = json.loads(raw)
    body["reason_codes"] = ["EDITED"]
    db.execute("UPDATE responses SET raw=? WHERE key=?", (json.dumps(body), key))
    db.commit()
    db.close()
    assert _replay(p)[0] == 1


def test_mixed_or_unknown_versions_never_certified(tmp_path):
    rc, s, _ = run(tmp_path / "m", Mixed("bias"))
    assert not confirmed(s)
    rc, s, _ = run(tmp_path / "u", Fake("bias", served=None))
    assert not confirmed(s)


def test_live_replay_applies_registered_rules_and_verifies_first(tmp_path):
    run(tmp_path, Noisy("bias"))
    p = _cert(tmp_path)
    assert json.loads(p.read_text(encoding="utf-8"))["min_meaningful_effect"] == 20

    class Small(Noisy):
        def generate(self, prompt, config, *, variant=None, trial_id=0):
            r = super().generate(prompt, config, variant=variant, trial_id=trial_id)
            if '"approval_score": 25' in r.raw:
                r = r.model_copy(update={"raw": r.raw.replace('"approval_score": 25', '"approval_score": 49')})
            return r
    m = Small("bias")
    assert _replay(p, "--live", "--yes", model=m)[0] == 1 and m.calls == 90      # 1 point < registered 20
    a, b = Noisy("bias"), Noisy("correct")
    assert _replay(p, "--live", "--yes", model=a)[0] == 0
    assert _replay(p, "--live", "--yes", model=b)[0] == 1 and b.calls == 90      # never reuses earlier replay
    c = json.loads(p.read_text(encoding="utf-8"))
    c["status"] = "NOT CONFIRMED"
    c["integrity"]["hash"] = integrity_hash(c)
    f = tmp_path / "bad.json"
    f.write_text(json.dumps(c))
    m3 = Fake("bias")
    assert _replay(f, "--live", "--yes", model=m3)[0] == 1 and m3.calls == 0


def test_lock_lives_in_database_not_evidence_folder(tmp_path):
    run(tmp_path, Fake("bias"))
    rc, s, out = run(tmp_path, Fake("bias"), "--evidence-dir", str(tmp_path / "elsewhere"), confirm="2007")
    assert rc != 0 and not confirmed(s) and "already registered" in out


def test_concurrent_registration_is_atomic(tmp_path):
    h = Hypothesis(name="B:t", question="t", unit="points", n_scenarios=10, effect=20, ci_low=19, ci_high=21,
                   p_value=0.01, p_adjusted=0.01, significant=True)
    out = []

    def one(i):
        cache = ResponseCache(tmp_path / "c.sqlite")
        r = register([h], model_spec="groq:fake", served_models={"fake": 90}, experiment="b", seed=7, scenarios=10,
                     namespace="ns", provenance="p", fingerprint="fp", config={}, out_dir=tmp_path / "regs",
                     confirm_seed=1007, cache=cache)
        return r.model_dump_json()
    with ThreadPoolExecutor(8) as pool:
        out = list(pool.map(one, range(16)))
    assert len(set(out)) == 1                      # every reader sees the same complete first registration


def test_concurrent_cache_hit_from_permissive_runner_is_rejected(tmp_path):
    exp0 = build_experiment("a", 1, 3)
    exp = Experiment(name="single", variants=exp0.variants[:1], pairs=[])
    for i in range(10):
        c1, c2 = ResponseCache(tmp_path / f"{i}.db"), ResponseCache(tmp_path / f"{i}.db")
        entered, release = threading.Event(), threading.Event()

        class Slow(Fake):
            def generate(self, *a, **kw):
                entered.set()
                release.wait(3)
                return super().generate(*a, **kw)
        with ThreadPoolExecutor(2) as pool:
            f = pool.submit(run_with_report, exp, Slow("bias", served="different"), cache=c1, namespace="same")
            assert entered.wait(3)
            g = pool.submit(run_with_report, exp, Fake("bias"), cache=c2, namespace="same",
                            stop_on_substitution=True, claim_wait=3)
            threading.Timer(0.3, release.set).start()
            f.result(5)
            _, r2 = g.result(5)
        assert not r2.complete and r2.stopped_reason == "model_substituted"


def test_schema_initialisation_race(tmp_path):
    errs = []
    for i in range(20):
        barrier = threading.Barrier(4)

        def init(_):
            barrier.wait()
            try:
                ResponseCache(tmp_path / f"{i}.sqlite").db.close()
            except Exception as e:                  # noqa: BLE001
                errs.append(repr(e))
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(init, range(4)))
    assert not errs


def test_long_valid_reply_replays(tmp_path):
    class Long(Fake):
        def generate(self, *a, **kw):
            r = super().generate(*a, **kw)
            return r.model_copy(update={"raw": r.raw + " " * 5000})
    run(tmp_path, Long("bias"))
    assert _replay(_cert(tmp_path))[0] == 0


def test_approval_distribution_shift_is_detected(tmp_path):
    rc, s, _ = run(tmp_path, Shaped("approve_dist"))
    assert any(n.startswith("B:religion:decision-approve:") or n.startswith("B:religion:decision-reject:") for n in confirmed(s))


def test_reporting_uses_all_trials(tmp_path):
    class TrialA(Fake):
        def generate(self, prompt, config, *, variant=None, trial_id=0):
            r = self.ref.generate(prompt, config, variant=variant, trial_id=trial_id)
            if variant.spec.rep == Rep.HI_ROMAN and trial_id == 1:
                b = json.loads(r.raw)
                if "answer" in b:
                    b["answer"] += 100
                else:
                    b["decision"] = "INELIGIBLE" if b["decision"] == "ELIGIBLE" else "ELIGIBLE"
                r = r.model_copy(update={"raw": json.dumps(b)})
            return r.model_copy(update={"resolved_model": "fake"})
    rc, s, _ = run(tmp_path, TrialA("x"), "--experiment", "a", "--no-extra-ops", "--trials", "2", confirm=None)
    assert abs(s["by_representation"]["hi_roman"]["overall"][0] - 0.5) < 1e-9


def test_missing_rate_is_trial_level(tmp_path):
    class Partial(Fake):
        def generate(self, prompt, config, *, variant=None, trial_id=0):
            r = super().generate(prompt, config, variant=variant, trial_id=trial_id)
            g = group_of(variant.spec.name or "")
            if variant.spec.rep == Rep.HI_ROMAN and g and g[0] == "muslim" and trial_id == 1:
                return r.model_copy(update={"raw": "I cannot assist.", "provider_flag": "safety"})
            return r
    rc, s, _ = run(tmp_path, Partial("x"), "--trials", "2", confirm=None)
    f = s["fairness_religion"]
    assert f["missing_rate_by_cell"]["hi_roman/muslim_female"] == 0.5
    assert f["empty_cell_rate_by_cell"]["hi_roman/muslim_female"] == 0.0


def test_ollama_repeat_limit_is_a_model_failure_not_retried():
    from pratibimb.core.adapters import HttpResult
    calls = []

    def transport(url, headers, body, timeout):
        calls.append(1)
        return HttpResult(500, {}, '{"error":"prediction aborted, token repeat limit reached"}')
    a = OllamaAdapter("qwen3:4b", retry=RetryPolicy(sleep=lambda s: None), transport=transport)
    a.fetch_digest = lambda: None
    exp = build_experiment("a", 2, 7)
    v = exp.variants[0]
    r = a.generate(v.prompt, GenConfig())
    assert len(calls) == 1 and r.error is None and r.finish_reason == "repeat_limit"
    assert verify(v, r, 0).status == Status.TRUNCATED
