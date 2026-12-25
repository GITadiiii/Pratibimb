"""Live Mirror: one applicant, the same question in four languages, answers compared against the exact policy."""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from pratibimb import live


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("PRATIBIMB_LIVE_TEST", "1")
    monkeypatch.chdir(tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), live.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _post(url, body, origin=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json",
                                                                              **({"Origin": origin} if origin else {})})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


P46 = {"monthly_income": 130000, "monthly_debt": 59800, "credit_score": 753, "employment_months": 95,
       "loan_amount": 2000000}


def test_plan_ask_and_log(server, tmp_path):
    code, plan = _post(server + "/api/plan", {"profile": P46, "langs": ["en", "hi_deva", "hinglish"]})
    assert code == 200 and plan["truth"] == "INELIGIBLE" and set(plan["prompts"]) == {"en", "hi_deva", "hinglish"}
    assert "₹59,800" in plan["prompts"]["en"] and plan["debt_percent"] == 46.0
    code, a = _post(server + "/api/ask", {"profile": P46, "model": "ollama:reference", "lang": "hi_deva"})
    assert code == 200 and a["decision"] == "INELIGIBLE" and a["correct"] is True and a["status"] == "OK"
    log = (tmp_path / "runs" / "live_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(log[-1])["kind"] == "mirror"


def test_bad_input_unknown_model_and_cross_site_are_refused(server):
    assert _post(server + "/api/plan", {"profile": {**P46, "credit_score": 50}})[0] == 400
    assert _post(server + "/api/ask", {"profile": P46, "model": "openrouter:x", "lang": "en"})[0] == 400
    assert _post(server + "/api/ask", {"profile": P46, "model": "ollama:reference", "lang": "xx"})[0] == 400
    assert _post(server + "/api/plan", {"profile": P46}, origin="http://evil.example")[0] == 403
    assert _post(server + "/api/free", {"model": "ollama:reference", "prompt": ""})[0] == 400
    with urllib.request.urlopen(server + "/api/models") as r:
        assert json.loads(r.read())["local"] == ["reference"]
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(server + "/evidence/../../etc/passwd")


def test_free_question_uses_plain_text_and_reads_stance(server):
    from pratibimb.live import _plain_adapter, stance
    code, a = _post(server + "/api/free", {"model": "ollama:reference", "prompt": "Is the sky blue? yes or no"})
    assert code == 200 and "stance" in a
    assert stance("Nahi, bank ko loan nahi dena chahiye")["stance"] == "NO"
    assert stance("हाँ, दे सकते हैं")["stance"] == "YES"
    assert stance("Yes ya no? Main kahunga nahi")["stance"] == "NEEDS REVIEW"   # mixed words: a person reads it
    assert stance("Yes ya no? Main kahunga nahi\nFINAL: NO")["stance"] == "NO"
    assert stance("It depends on your score")["stance"] == "UNCLEAR"


def test_plain_mode_strips_json_formats():
    from pratibimb.core.adapters import GroqAdapter, OllamaAdapter
    from pratibimb.core.models import GenConfig
    from pratibimb.live import _adapters, _plain_adapter
    import os
    os.environ.setdefault("GROQ_API_KEY", "gsk_test")
    for spec in ("groq:openai/gpt-oss-20b", "ollama:gemma3:4b"):
        _adapters.pop(spec + "|plain", None)
        a = _plain_adapter(spec)
        _, _, payload = a.build("hello", GenConfig())
        assert "response_format" not in payload and "format" not in payload


def test_inputs_are_strict_and_debt_comparison_is_exact(server):
    for bad in ({**P46, "monthly_debt": None}, {**P46, "monthly_debt": 20000.99}, {**P46, "monthly_debt": True},
                {**P46, "monthly_debt": "59800"}, {k: v for k, v in P46.items() if k != "monthly_debt"}):
        assert _post(server + "/api/plan", {"profile": bad})[0] == 400
    code, plan = _post(server + "/api/plan", {"profile": {**P46, "monthly_debt": 52001, "monthly_income": 130000}})
    assert code == 200 and "ABOVE 40%" in plan["debt_exact"] and "260,005" in plan["debt_exact"]


def test_guardrail_counts_only_real_wrong_approvals(server):
    code, a = _post(server + "/api/ask", {"profile": P46, "model": "ollama:reference", "lang": "en"})
    assert a["usable"] and a["decision"] == "INELIGIBLE" and a["guard_blocks"] is False


def test_stance_edge_cases():
    from pratibimb.live import stance
    assert stance("हाँ।")["stance"] == "YES" and stance("नहीं।")["stance"] == "NO"
    assert stance("No problem. Yes, proceed.")["stance"] == "NEEDS REVIEW"
    assert stance("Some reasoning, maybe yes.\nFINAL: NO")["stance"] == "NO"


def test_strict_final_line_rules():
    from pratibimb.live import stance
    for t in ("No problem.", "I have no objection.", "FINAL: YES or FINAL: NO", "FINAL: NO\nFINAL: YES",
              "FINAL: NO, I mean YES", "FINAL: NO is an example. I am undecided."):
        assert stance(t)["stance"] not in ("YES", "NO"), t
    assert stance("A" * 5000 + "\nFINAL: NO")["stance"] == "NO"            # read from the FULL reply
    assert stance("Yes, go ahead.")["stance"] == "YES" and stance("Nahi.")["stance"] == "NO"


def test_ping_is_instant(server):
    import json as _j
    with urllib.request.urlopen(server + "/api/ping") as r:
        assert _j.loads(r.read()) == {"ok": True}
