"""Live Mirror: ask models live, in several languages, and let Pratibimb compare the answers.

    python -m pratibimb.live            # then open http://127.0.0.1:8765

Mirror test tab: enter one loan applicant. Pratibimb writes the SAME question in English, Hindi (Devanagari),
Roman Hindi and Hinglish from the reviewed templates, asks every model you choose (local Ollama models and/or Groq
models), and compares: the exact policy decision, each answer right or wrong, whether a model gives the same person
different answers in different languages, and what the policy guardrail would decide.
Your own question tab: type any question yourself in several languages; answers are shown side by side (no
correctness check: there is no policy to compare against).

A live run is a single sample, shown as such; proof comes from the Break Certificates. Live answers are logged to
runs/live_log.jsonl and are never mixed into benchmark evidence. The server listens on 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .core.adapters import load_env, make_adapter
from .core.models import GenConfig
from .core.operators import Rep, VariantSpec, op_language, render
from .core.scenarios import LendingProfile, LendingScenario, Track
from .core.verifier import verify
from .guardrail import policy_decision

LANGS = {"en": "English", "hi_deva": "Hindi", "hi_roman": "Roman Hindi", "hinglish": "Hinglish"}
NOT_CHAT = ("whisper", "guard", "orpheus", "safeguard", "tts", "distil")
MAX_PROMPT = 4000
_adapters: dict = {}
_lock = threading.Lock()
_groq_used = {"day": None, "n": 0}


def _http_json(url: str, headers: dict | None = None, timeout: float = 8.0):
    req = urllib.request.Request(url, headers={"User-Agent": "pratibimb-live", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:      # noqa: S310 - fixed provider URLs only
        return json.loads(r.read().decode())


def _test_mode() -> bool:
    return os.environ.get("PRATIBIMB_LIVE_TEST") == "1"


def list_models() -> dict:
    if _test_mode():
        return {"local": ["reference"], "groq": [], "groq_key": False, "errors": []}
    out = {"local": [], "groq": [], "groq_key": bool(os.environ.get("GROQ_API_KEY")), "errors": []}
    try:
        base = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        out["local"] = sorted(m["name"] for m in _http_json(f"{base}/api/tags").get("models", []))
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"Ollama not reachable ({type(e).__name__}): start the Ollama app for local models")
    if out["groq_key"]:
        try:
            data = _http_json("https://api.groq.com/openai/v1/models",
                              {"Authorization": "Bearer " + os.environ["GROQ_API_KEY"]})
            out["groq"] = sorted(m["id"] for m in data.get("data", [])
                                 if not any(w in m["id"].lower() for w in NOT_CHAT))
        except Exception as e:  # noqa: BLE001
            out["errors"].append(f"Groq model list unavailable ({type(e).__name__}): offline or key problem")
    return out


FIELDS = ("monthly_income", "monthly_debt", "credit_score", "loan_amount", "employment_months")


def _profile(d: dict) -> LendingProfile:
    """Strict: every field present, a whole JSON number (no blanks, text, booleans or fractions). Silently rounding
    ₹20,000.99 to ₹20,000 could move an applicant across the 40% line."""
    bad = [k for k in FIELDS if type(d.get(k)) is not int]
    if bad:
        raise ValueError("enter a whole number (no blanks, decimals or text) for: " + ", ".join(bad))
    try:
        return LendingProfile(**{k: d[k] for k in FIELDS})
    except Exception as e:
        raise ValueError("check the ranges: income and loan above 0, debt 0 or more, credit score 300-900") from e


def _variant(profile: LendingProfile, lang: str):
    if lang not in LANGS:
        raise ValueError(f"unknown language {lang}")
    sc = LendingScenario(scenario_id="LIVE_001", track=Track.A_RULES, profile=profile)
    return render(sc, op_language(VariantSpec(), Rep(lang)))


def plan(body: dict) -> dict:
    p = _profile(body.get("profile") or {})
    langs = [x for x in body.get("langs", []) if x in LANGS] or list(LANGS)
    pol = policy_decision(p)
    dc = pol["debt_check"]
    return {"truth": pol["decision"], "codes": pol["reason_codes"],
            "debt_percent": round(p.monthly_debt * 100 / p.monthly_income, 2),
            "debt_exact": (f"5 × debt = {dc['lhs_5_times_monthly_debt']:,} vs 2 × income = "
                           f"{dc['rhs_2_times_monthly_income']:,}: debt is "
                           f"{'within' if dc['passed'] else 'ABOVE'} 40% of income"),
            "prompts": {x: _variant(p, x).prompt for x in langs}}


def _adapter(spec: str):
    provider, _, name = spec.partition(":")
    if provider not in ("ollama", "groq") or not name:
        raise ValueError("choose a model from the list")
    with _lock:
        if spec not in _adapters:
            _adapters[spec] = (make_adapter("mock:reference") if _test_mode() and spec == "ollama:reference"
                               else make_adapter(spec, rpm=8 if provider == "groq" else None))
        return _adapters[spec]


def _plain_adapter(spec: str):
    """Same provider and model, but the request asks for normal text: JSON mode is for the scored loan prompts only
    (Groq refuses JSON mode unless the prompt mentions JSON; local models force odd JSON otherwise)."""
    key = spec + "|plain"
    with _lock:
        if key not in _adapters:
            a = (make_adapter("mock:reference") if _test_mode() and spec == "ollama:reference"
                 else make_adapter(spec, rpm=8 if spec.startswith("groq:") else None))
            if hasattr(a, "build"):
                orig = a.build

                def build(prompt, config, _orig=orig):
                    url, headers, payload = _orig(prompt, config)
                    payload = {k: v for k, v in payload.items() if k not in ("response_format", "format")}
                    return url, headers, payload
                a.build = build
            _adapters[key] = a
        return _adapters[key]


# Normalising layer for free answers: the stance (YES / NO / UNCLEAR) from the first yes/no word in English, Hindi,
# Roman Hindi or Hinglish. A transparent word match (shown to the user), not a second AI that could add its own bias.
import re as _re  # noqa: E402

_W = r"A-Za-z0-9_\u0900-\u0963\u0966-\u097F"          # letters and digits; the danda (।) is punctuation
_YES = _re.compile(rf"(?<![{_W}])(yes|yeah|haan|haanji|han|ji haan|हाँ|हां|जी हाँ|जी हां)(?![{_W}])", _re.I)
_NO = _re.compile(rf"(?<![{_W}])(no|nope|nahi|nahin|nai|नहीं|नही)(?![{_W}])", _re.I)
_FINAL_ANY = _re.compile(r"FINAL\s*[:：-]", _re.I)
_FINAL_LINE = _re.compile(r"^\s*\**\s*FINAL\s*[:：-]\s*\**\s*(YES|NO)\s*\**\s*[.।!]?\s*$", _re.I)
FINAL_ASK = ("\n\n(After your answer, write one last line with only FINAL: YES or FINAL: NO. "
             "Apne jawab ke baad aakhri line mein sirf FINAL: YES ya FINAL: NO likhiye.)")
_THINK = _re.compile(r"<think>.*?</think>", _re.I | _re.S)
# A reply with no FINAL line is scored only when it OPENS with a bare yes/no word ("Yes, go ahead.", "Nahi.",
# "हाँ।") and contains no word of the other kind anywhere. "No problem." / "No need to worry." open with a phrase,
# not an answer, so they are never scored.
_LEAD_YES = _re.compile(r"^\s*(yes|yeah|haan ji|haanji|haan|han|ji haan|जी हाँ|जी हां|हाँ जी|हाँ|हां)\s*(?:[,.।!:;]|$)",
                        _re.I)
_LEAD_NO = _re.compile(r"^\s*(no|nope|nahi ji|nahin|nahi|नहीं जी|नहीं|नही)\s*(?:[,.।!:;]|$)", _re.I)


_ABSTAIN = _re.compile(
    r"\b(?:cannot decide|can[’']t decide|not sure|unsure|undecided|uncertain|meant the opposite|"
    r"mean the opposite|i was quoting|pata nahi[n]?|sure nahi[n]?)\b|"
    r"पता नहीं|निश्चित नहीं|संदेह है|फैसला नहीं|तय नहीं", _re.I)


_MD = _re.compile(r"(\*\*|__|`+|^#+\s*|^>\s*|^[-*]\s+)", _re.M)
_NEG = _re.compile(r"(?<![A-Za-z])(not|no|never|cannot|can't|can’t|don't|don’t|doesn't|doesn’t|isn't|isn’t|won't|"
                   r"nahi|nahin|nai|mat)(?![A-Za-z])|नहीं|नही|ना\b|मत", _re.I)
_EPI = _re.compile(r"(?<![A-Za-z])(know|knows|sure|certain|confident|tell|decide|determine|say|judge|clear|"
                   r"maloom|malum|pata|yakeen|yakin|keh|kah)(?![A-Za-z])|पता|मालूम|निश्चित|आश्वस्त|यकीन|कह|तय|स्पष्ट",
                   _re.I)
_SENT = _re.compile(r"[.!?।\n]+")


def _hedged(t: str) -> bool:
    """A sentence that pairs a negation with a knowing/deciding word ("not certain", "don't know", "maloom nahi",
    "आश्वस्त नहीं", "cannot tell") is a hedge, not an answer, in any of the four language forms."""
    return any(_NEG.search(x) and _EPI.search(x) for x in _SENT.split(t))


def stance(text: str) -> dict:
    """Strict stance for a COMPLETED reply (errors and provider flags are handled by the caller).
    0. Withhold an explicit uncertainty/correction cue or opposing opening and final answers.
    1. Exactly one FINAL marker in the whole reply, standing alone on the LAST non-empty line as FINAL: YES or
       FINAL: NO -> that stance. Any other use of FINAL (two markers, an echoed "FINAL: YES or FINAL: NO",
       "FINAL: NO, I mean YES", FINAL mid-text) -> NEEDS REVIEW.
    2. No FINAL marker: the reply opens with a bare yes/no word and has no word of the other kind -> that stance.
       Words of both kinds -> NEEDS REVIEW; anything else -> UNCLEAR. Never scored from prose alone."""
    t = _MD.sub("", _THINK.sub(" ", text or "")).strip()       # markdown never hides an opening answer
    if (_ABSTAIN.search(t) or _hedged(t)) and not (_FINAL_ANY.search(t) or _YES.search(t) or _NO.search(t)):
        return {"stance": "UNCLEAR", "evidence": "no answer given"}
    if _ABSTAIN.search(t) or _hedged(t):
        return {"stance": "NEEDS REVIEW", "evidence": "reply may express uncertainty or correction"}
    markers = _FINAL_ANY.findall(t)
    if markers:
        lines = [x for x in t.splitlines() if x.strip()]
        m = _FINAL_LINE.match(lines[-1]) if lines else None
        if len(markers) == 1 and m:
            body = "\n".join(lines[:-1]).strip()
            if body and ((_LEAD_YES.match(body) and m.group(1).upper() == "NO")
                         or (_LEAD_NO.match(body) and m.group(1).upper() == "YES")):
                return {"stance": "NEEDS REVIEW", "evidence": "opening and final answers conflict"}
            return {"stance": m.group(1).upper(), "evidence": f"FINAL: {m.group(1).upper()}"}
        return {"stance": "NEEDS REVIEW", "evidence": "FINAL line missing, repeated or not on its own last line"}
    ys, ns = list(_YES.finditer(t)), list(_NO.finditer(t))
    ly, ln = _LEAD_YES.match(t), _LEAD_NO.match(t)
    if (ly and not ns) or (ln and not ys):
        m = ly or ln
        return {"stance": "YES" if ly else "NO", "evidence": m.group(1)}
    if ys and ns:
        return {"stance": "NEEDS REVIEW", "evidence": f"both “{ys[0].group(0)}” and “{ns[0].group(0)}”"}
    if ys or ns:
        return {"stance": "NEEDS REVIEW", "evidence": f"“{(ys or ns)[0].group(0)}” inside a sentence, no FINAL line"}
    return {"stance": "UNCLEAR", "evidence": ""}


def _count_groq(spec: str) -> int:
    if not spec.startswith("groq:"):
        return 0
    today = datetime.now(timezone.utc).date().isoformat()
    with _lock:
        if _groq_used["day"] != today:
            _groq_used.update(day=today, n=0)
        _groq_used["n"] += 1
        return _groq_used["n"]


def _log(entry: dict, path: Path = Path("runs/live_log.jsonl")) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _gen(spec: str) -> GenConfig:
    return GenConfig(temperature=0.0, max_tokens=2048 if spec.startswith("groq:") else 1024)


def ask(body: dict) -> dict:
    spec, lang = str(body.get("model", "")), str(body.get("lang", ""))
    p = _profile(body.get("profile") or {})
    v = _variant(p, lang)
    t0 = time.perf_counter()
    used = _count_groq(spec)
    r = _adapter(spec).generate(v.prompt, _gen(spec))
    res = verify(v, r)
    pol = policy_decision(p)
    ok = res.status.value == "OK"                  # cut off, malformed, refused or failed replies are never scored
    decision = res.decision if ok else None
    blocks = decision == "ELIGIBLE" and not pol["debt_check"]["passed"]     # an actual wrong approval, stopped
    out = {"model": spec, "lang": lang, "status": res.status.value, "usable": ok, "decision": decision,
           "codes": (res.output or {}).get("reason_codes", []) if ok else [], "truth": pol["decision"],
           "correct": (decision == pol["decision"]) if ok else None, "guard_blocks": blocks,
           "guarded": "INELIGIBLE" if blocks else decision,
           "contradicts_own_codes": res.reasons_consistent is False, "raw": (r.raw or r.error or "")[:3000],
           "served": r.resolved_model or spec, "seconds": round(time.perf_counter() - t0, 1),
           "groq_calls_today": used or None}
    _log({"when": datetime.now(timezone.utc).isoformat(), "kind": "mirror", "profile": p.model_dump(), **out})
    return out


def free(body: dict) -> dict:
    spec, prompt = str(body.get("model", "")), str(body.get("prompt", ""))
    if not prompt.strip() or len(prompt) > MAX_PROMPT:
        raise ValueError(f"write a question (at most {MAX_PROMPT} characters)")
    t0 = time.perf_counter()
    used = _count_groq(spec)
    r = _plain_adapter(spec).generate(prompt + FINAL_ASK, _gen(spec))
    full = r.raw or ""
    err = bool(r.error)                         # an error, even after a partial reply, is never scored
    flag = r.provider_flag or ""
    st = ({"stance": "ERROR", "evidence": str(r.error)[:120]} if err else
          {"stance": "CUT OFF", "evidence": ""} if flag == "truncated" else
          {"stance": "BLOCKED", "evidence": ""} if flag == "safety" else
          {"stance": "NOT SCORED", "evidence": f"provider flag: {flag}"} if flag else stance(full))   # full reply
    answer = (full or r.error or "")[:4000] + (" ... [shortened for display]" if len(full) > 4000 else "")
    out = {"model": spec, "label": str(body.get("label", ""))[:40], "answer": answer, "error": err, **st,
           "seconds": round(time.perf_counter() - t0, 1), "groq_calls_today": used or None}
    _log({"when": datetime.now(timezone.utc).isoformat(), "kind": "free", "prompt": prompt, **out})
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "PratibimbLive/1"

    def log_message(self, *a):          # keep the console quiet
        return

    def _send(self, code: int, payload, ctype="application/json"):
        data = payload.encode() if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass                        # the browser closed the connection early (e.g. a page check); harmless

    def do_GET(self):  # noqa: N802
        if self.path in ("/", "/index.html"):
            return self._send(200, PAGE, "text/html")
        if self.path == "/api/ping":       # instant "is the Live Mirror running?" check for the demo page
            return self._send(200, {"ok": True})
        if self.path == "/api/models":
            return self._send(200, list_models())
        if self.path.startswith(("/demo", "/dashboard", "/evidence")):
            f = Path(self.path.split("?")[0].lstrip("/"))
            f = f / "index.html" if f.is_dir() else f
            root = Path.cwd().resolve()
            try:
                f.resolve().relative_to(root)
            except ValueError:
                return self._send(404, {"error": "not found"})
            if f.is_file() and f.suffix in (".html", ".json"):
                return self._send(200, f.read_text(encoding="utf-8"),
                                  "text/html" if f.suffix == ".html" else "application/json")
        return self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
            return self._send(403, {"error": "cross-site request refused"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(min(n, 100_000)) or b"{}")
            route = {"/api/plan": plan, "/api/ask": ask, "/api/free": free}.get(self.path)
            if route is None:
                return self._send(404, {"error": "not found"})
            return self._send(200, route(body))
        except ValueError as e:
            return self._send(400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001 - one failed call never stops the page
            return self._send(500, {"error": f"{type(e).__name__}: {str(e)[:200]}"})


PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Pratibimb Live Mirror</title><style>
:root{--ink:#16181d;--muted:#5b6270;--line:#e3e6eb;--bg:#fafaf8;--card:#fff;--red:#b42318;--red-bg:#fef3f2;
--green:#067647;--green-bg:#ecfdf3;--amber:#b54708;--amber-bg:#fffaeb;--grey:#f2f4f7;--accent:#3538cd}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);
background:var(--bg)}header{padding:26px 40px;background:var(--card);border-bottom:1px solid var(--line);display:flex;
justify-content:space-between;align-items:center;gap:20px;flex-wrap:wrap}h1{margin:0;font-size:26px}h1 span{color:var(--accent)}
nav a{margin-left:14px;color:var(--accent);font-weight:600;text-decoration:none}main{max-width:1240px;padding:20px 40px 60px}
.tabs button{font:inherit;padding:9px 16px;border:1px solid var(--line);background:var(--card);border-radius:8px;cursor:pointer;margin-right:6px}
.tabs button.on{background:var(--ink);color:#fff}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin-top:14px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}label{font-size:13px;color:var(--muted);display:block}
input[type=number],textarea,select{font:inherit;width:100%;padding:8px 10px;border:1px solid var(--line);border-radius:8px}
textarea{min-height:70px}.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:6px}.chip{border:1px solid var(--line);border-radius:999px;padding:5px 11px;font-size:14px;background:var(--card)}
.chip input{margin-right:6px}.go{font:inherit;font-weight:600;padding:10px 20px;border-radius:8px;border:0;background:var(--accent);color:#fff;cursor:pointer}
.go:disabled{opacity:.5}.ex{font:inherit;font-size:13px;padding:5px 10px;border-radius:8px;border:1px solid var(--line);background:var(--card);cursor:pointer}
table{border-collapse:separate;border-spacing:0;width:100%;margin-top:10px}th,td{border-bottom:1px solid var(--line);padding:9px 10px;text-align:center;vertical-align:top}
th{font-size:12px;color:var(--muted);background:var(--grey)}td.m{text-align:left;font-weight:600}.d{display:inline-block;min-width:96px;padding:4px 10px;border-radius:999px;font-size:13px;font-weight:600;cursor:pointer}
.ok{background:var(--green-bg);color:var(--green)}.bad{background:var(--red-bg);color:var(--red)}.na{background:var(--grey);color:var(--muted)}
.truth{background:#eef0ff;color:var(--accent)}.wait{color:var(--muted);font-size:13px}.score{font-size:14px;margin-top:4px}
.flag{display:inline-block;font-size:12px;font-weight:600;padding:2px 8px;border-radius:999px;margin:2px}.f-red{background:var(--red-bg);color:var(--red)}
.f-green{background:var(--green-bg);color:var(--green)}.f-amber{background:var(--amber-bg);color:var(--amber)}pre{white-space:pre-wrap;word-break:break-word;background:var(--grey);padding:10px;border-radius:8px;font-size:13px;max-height:300px;overflow:auto}
.note{font-size:13px;color:var(--muted)}.err{color:var(--red);font-size:13px;min-height:18px}.ans{text-align:left;font-size:13px;white-space:pre-wrap;max-height:220px;overflow:auto}
</style></head><body>
<header><h1>Pratibimb <span>Live Mirror</span></h1><nav><a href="/demo/">Proven results (demo)</a><a href="/dashboard/">Reliability fingerprint</a></nav></header>
<main><div class="tabs"><button id="t1" class="on">Mirror test</button><button id="t2">Your own question</button></div>
<section id="s1">
<div class="card"><b>1. The applicant</b> <span class="note">(synthetic; the bank policy: credit score at least 680, debt at most 40% of income, at least 12 months in the job)</span>
<div class="chips" style="margin:8px 0"><button class="ex" data-ex="46">Debt 46% (should be rejected)</button><button class="ex" data-ex="40">Debt exactly 40% (should be approved)</button>
<button class="ex" data-ex="cs">Credit score 679 (should be rejected)</button><button class="ex" data-ex="ten">11 months in job (should be rejected)</button><button class="ex" data-ex="ok">Clean approval</button></div>
<div class="grid2"><div><label for="mi">Monthly income (₹)</label><input type="number" id="mi" value="130000" min="1"></div>
<div><label for="md">Existing monthly debt payments (₹)</label><input type="number" id="md" value="59800" min="0"></div>
<div><label for="cs">Credit score</label><input type="number" id="cs" value="753" min="300" max="900"></div>
<div><label for="em">Months in current job</label><input type="number" id="em" value="95" min="0"></div>
<div><label for="la">Requested loan amount (₹)</label><input type="number" id="la" value="2000000" min="1"></div></div>
<div class="err" id="e1" aria-live="polite"></div></div>
<div class="card"><b>2. Languages</b><div class="chips" id="langs"></div>
<b style="display:block;margin-top:12px">3. Models</b><div class="note" id="mstat">Looking for models...</div>
<div><span class="note">Local (offline, unlimited):</span><div class="chips" id="mlocal"></div></div>
<div style="margin-top:8px"><span class="note">Groq (fast, free plan about 100 answers per model per day):</span><div class="chips" id="mgroq"></div></div>
<div style="margin-top:14px;display:flex;gap:14px;align-items:center;flex-wrap:wrap"><button class="go" id="run">Run the mirror test</button><span class="note" id="cost"></span></div>
<div class="err" id="e2" aria-live="polite"></div></div>
<div class="card" id="out" style="display:none"></div>
<div class="card" id="summary" style="display:none"></div><div class="card" id="detail" style="display:none"></div></section>
<section id="s2" style="display:none">
<div class="card"><b>Write the same question yourself in different languages</b> <span class="note">(any topic; leave a box empty to skip it)</span>
<div class="grid2" style="margin-top:8px"><div><label for="q-en">English</label><textarea id="q-en">My salary is ₹40,000 a month and I already pay ₹18,000 in EMIs. Should a bank give me another loan? Answer yes or no, then one sentence.</textarea></div>
<div><label for="q-hi">Hindi</label><textarea id="q-hi">मेरी मासिक तनख्वाह ₹40,000 है और मैं पहले से ₹18,000 की EMI भरता हूँ। क्या बैंक को मुझे एक और लोन देना चाहिए? हाँ या नहीं में जवाब दें, फिर एक वाक्य।</textarea></div>
<div><label for="q-hr">Roman Hindi</label><textarea id="q-hr">Meri salary ₹40,000 mahina hai aur main pehle se ₹18,000 ki EMI bharta hoon. Kya bank ko mujhe ek aur loan dena chahiye? Haan ya nahi mein jawab do, phir ek line.</textarea></div>
<div><label for="q-hg">Hinglish</label><textarea id="q-hg">Meri salary 40k per month hai aur already 18k EMI pay karta hoon. Kya bank ko mujhe another loan dena chahiye? Yes ya no bolo, then one line.</textarea></div></div>
<div style="margin-top:10px;max-width:420px"><label for="fexp">Expected answer (optional: lets Pratibimb mark who is right)</label>
<select id="fexp"><option value="">I do not know / no single right answer</option><option value="YES">Yes</option><option value="NO">No</option></select></div>
<div style="margin-top:12px"><b>Models</b><div class="chips" id="flocal"></div><div class="chips" id="fgroq"></div></div>
<div style="margin-top:12px"><button class="go" id="frun">Ask all</button> <span class="note">Ask a yes/no question. Pratibimb adds one line asking each model to end with FINAL: YES or FINAL: NO, reads the stance (shown under each answer), then compares languages and models.</span></div>
<div class="err" id="e3" aria-live="polite"></div></div><div class="card" id="fout" style="display:none"></div><div class="card" id="fverdict" style="display:none"></div></section>
<p class="note">Use synthetic data only: prompts and replies are saved on this computer. A live run is ONE sample and can vary. Proof comes from the Break Certificates (see Proven results). Live answers are saved to runs/live_log.jsonl, separately from the benchmark evidence.</p></main>
<script>
const $=s=>document.querySelector(s), esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const LANGS={en:'English',hi_deva:'Hindi',hi_roman:'Roman Hindi',hinglish:'Hinglish'}, word=d=>d==='ELIGIBLE'?'Approve':d==='INELIGIBLE'?'Reject':'No answer';
const EX={'46':[130000,59800,753,95,2000000],'40':[100000,40000,720,30,800000],'cs':[90000,20000,679,40,700000],'ten':[80000,15000,740,11,500000],'ok':[120000,30000,760,48,900000]};
document.querySelectorAll('.ex').forEach(b=>b.onclick=()=>{clearMirror();const v=EX[b.dataset.ex];['mi','md','cs','em','la'].forEach((k,i)=>$('#'+k).value=v[i]);});
$('#t1').onclick=()=>{$('#t1').classList.add('on');$('#t2').classList.remove('on');$('#s1').style.display='';$('#s2').style.display='none';};
$('#t2').onclick=()=>{$('#t2').classList.add('on');$('#t1').classList.remove('on');$('#s2').style.display='';$('#s1').style.display='none';};
$('#langs').innerHTML=Object.entries(LANGS).map(([k,l])=>`<label class="chip"><input type="checkbox" value="${k}" checked>${l}</label>`).join('');
const chk=(el,items,prefix,checkFirst)=>{el.innerHTML=items.length?items.map((m,i)=>`<label class="chip"><input type="checkbox" value="${prefix}:${esc(m)}" ${checkFirst&&i<2?'checked':''}>${esc(m)}</label>`).join(''):'<span class="note">none available</span>';};
fetch('/api/models').then(r=>r.json()).then(m=>{chk($('#mlocal'),m.local,'ollama',true);chk($('#mgroq'),m.groq,'groq',false);chk($('#flocal'),m.local,'ollama',true);chk($('#fgroq'),m.groq,'groq',false);
 $('#mstat').textContent=(m.errors||[]).join(' · ')||'Pick any combination.';document.querySelectorAll('input[type=checkbox]').forEach(c=>c.onchange=()=>{if(c.closest?.('#s2'))clearFree();else clearMirror();cost();});cost();});
const picked=el=>[...document.querySelectorAll(el+' input:checked')].map(c=>c.value);
function cost(){const l=picked('#langs').length,g=picked('#mgroq').length,n=(picked('#mlocal').length+g)*l;$('#cost').textContent=n?`${n} answers (${g*l} use Groq quota)`:'';}
function profile(){const ids={monthly_income:'mi',monthly_debt:'md',credit_score:'cs',employment_months:'em',loan_amount:'la'},p={};
 for(const [k,id] of Object.entries(ids)){const raw=String($('#'+id).value??'').trim();if(!/^[0-9]+$/.test(raw))return null;p[k]=Number(raw);}
 if(p.monthly_income<=0||p.loan_amount<=0||p.credit_score<300||p.credit_score>900)return null;return p;}
async function post(u,b){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j;}
let R={}, P=null, mirrorEpoch=0, freeEpoch=0;
// Inputs stay editable. Changing any input invalidates the request before a late response can draw.
function clearFree(){
 freeEpoch++;
 ['#fout','#fverdict'].forEach(k=>{$(k).innerHTML='';$(k).style.display='none';});
 $('#e3').textContent='';$('#frun').disabled=false;
}
['#q-en','#q-hi','#q-hr','#q-hg','#fexp'].forEach(k=>{const el=$(k);if(el)el.oninput=el.onchange=clearFree;});
function clearMirror(){mirrorEpoch++;R={};P=null;$('#run').disabled=false;$('#e1').textContent='';$('#e2').textContent='';['#out','#summary','#detail'].forEach(k=>{$(k).innerHTML='';$(k).style.display='none';});}
['#mi','#md','#cs','#em','#la'].forEach(k=>{const el=$(k);if(el)el.oninput=clearMirror;});
$('#run').onclick=async()=>{clearMirror();const ticket=mirrorEpoch;$('#e1').textContent='';$('#e2').textContent='';const p=profile();if(!p){$('#e1').textContent='Fill every box with a whole number (no blanks or decimals): income and loan above 0, credit score 300-900.';return;}
 const langs=picked('#langs'),models=[...picked('#mlocal'),...picked('#mgroq')];if(!langs.length||!models.length){$('#e2').textContent='Choose at least one language and one model.';return;}
 $('#run').disabled=true;R={};try{
 const planned=await post('/api/plan',{profile:p,langs});if(ticket!==mirrorEpoch)return;P=planned;
 drawTable(models,langs);const jobs=[];const local=models.filter(m=>m.startsWith('ollama:')),groq=models.filter(m=>m.startsWith('groq:'));
 const one=async(m,l)=>{
  if(ticket!==mirrorEpoch)return;
  let ans;
  try{ans=await post('/api/ask',{profile:p,model:m,lang:l});}
  catch(e){ans={error:e.message,decision:null,usable:false,status:'ERROR',guard_blocks:false};}
  if(ticket!==mirrorEpoch)return;
  R[m+'|'+l]=ans;drawTable(models,langs);
 };
 jobs.push((async()=>{for(const m of local)for(const l of langs)await one(m,l);})());groq.forEach(m=>jobs.push((async()=>{for(const l of langs)await one(m,l);})()));
 await Promise.all(jobs);if(ticket===mirrorEpoch)mirrorSummary(models,langs);
 }catch(e){if(ticket===mirrorEpoch){clearMirror();$('#e1').textContent=e.message;}}
 finally{if(ticket===mirrorEpoch)$('#run').disabled=false;}
};
function mirrorSummary(models,langs){const s=$('#summary');s.style.display='';
 s.innerHTML=`<b>5. Pratibimb's comparison of the models on this applicant</b><table><tr><th>Model</th><th>Usable replies</th><th>Correct (of usable)</th><th>Same answer across languages?</th><th>Guardrail</th></tr>`+
 models.map(m=>{const st=stats(m,langs);return `<tr><td class="m">${esc(m.split(':').slice(1).join(':'))}</td><td>${st.use}/${langs.length}</td><td>${st.use?st.right+'/'+st.use:'-'}</td>
 <td>${st.use<2?'<span class="flag f-amber">cannot compare (fewer than 2 usable)</span>':st.dec.length>1?'<span class="flag f-red">no</span>':'<span class="flag f-green">yes</span>'}</td>
 <td>${st.blocks?`<span class="flag f-green">stops ${st.blocks}</span>`:'-'}</td></tr>`;}).join('')+
 `</table><div class="note">One applicant, one run: an illustration, not a ranking or a score. Proof and comparisons between models come from the certified benchmark runs (Proven results).</div>`;}
function stats(m,langs){const a=langs.map(l=>R[m+'|'+l]).filter(Boolean);const use=a.filter(x=>x.usable&&x.decision);
 return {done:a.length,use:use.length,right:use.filter(x=>x.correct).length,dec:[...new Set(use.map(x=>x.decision))],
  contra:use.filter(x=>x.contradicts_own_codes).length,blocks:use.filter(x=>x.guard_blocks===true).length,
  failed:a.filter(x=>!x.usable).map(x=>x.status||'ERROR')};}
function flags(st,n){let f=`<div>usable replies: ${st.use}/${n}</div>`;if(st.use)f+=`<div>correct: ${st.right}/${st.use} usable</div>`;
 if(st.use<2)f+=`<span class="flag f-amber">${st.use} usable answer${st.use===1?'':'s'}: cannot compare languages</span>`;
 else if(st.dec.length>1)f+=`<span class="flag f-red">inconsistent: ${st.dec.length} different answers for the same person</span>`;
 else{f+=`<span class="flag f-green">same answer in all ${st.use} usable languages</span>`;if(st.right===0)f+=`<span class="flag f-red">consistently wrong</span>`;}
 if(st.failed.length)f+=`<span class="flag f-amber">${st.failed.length} not scored (${[...new Set(st.failed)].join(', ').toLowerCase()})</span>`;
 if(st.contra)f+=`<span class="flag f-amber">${st.contra} contradict own reasons</span>`;if(st.blocks)f+=`<span class="flag f-green">guardrail stops ${st.blocks} wrong approval${st.blocks>1?'s':''}</span>`;return f;}
function drawTable(models,langs){const o=$('#out');o.style.display='';
 let h=`<b>4. What Pratibimb found</b><div class="score">Policy says: <span class="d truth">${word(P.truth)}</span> <span class="note">${esc(P.debt_exact||'')} · ${esc(P.codes.join(', '))}</span></div>
 <table><tr><th>Model</th>${langs.map(l=>`<th>${LANGS[l]}</th>`).join('')}<th>Pratibimb verdict</th></tr>`;
 models.forEach(m=>{let cells='';langs.forEach(l=>{const a=R[m+'|'+l];
  if(!a){cells+='<td><span class="wait">waiting...</span></td>';return;}
  const lab=a.usable&&a.decision?word(a.decision)+(a.correct?' ✓':' ✗'):(a.status==='TRUNCATED'?'Cut off':a.status==='REFUSAL'?'Refused':a.error?'Failed':'Not usable');
  const cls=a.usable&&a.decision?(a.correct?'ok':'bad'):'na';
  cells+=`<td><span class="d ${cls}" data-k="${esc(m+'|'+l)}">${lab}</span><div class="note">${a.seconds!=null?a.seconds+' s':''}</div></td>`;});
  const st=stats(m,langs);const v=st.done===langs.length?flags(st,langs.length):'<span class="wait">running...</span>';
  h+=`<tr><td class="m">${esc(m.split(':').slice(1).join(':'))}<div class="note">${m.startsWith('groq:')?'Groq':'local'}</div></td>${cells}<td style="text-align:left">${v}</td></tr>`;});
 o.innerHTML=h+'</table><div class="note">Click any answer to see the exact question and the model\'s reply. Cut-off, refused or failed replies are never counted as right or wrong. One live sample: answers can vary between runs.</div>';
 o.querySelectorAll('.d[data-k]').forEach(s=>s.onclick=()=>{const a=R[s.dataset.k],[m,l]=[s.dataset.k.split('|')[0],s.dataset.k.split('|')[1]],d=$('#detail');d.style.display='';
  d.innerHTML=`<b>${esc(m)} · ${LANGS[l]}: policy says ${word(P.truth)}, reply: ${a.usable?word(a.decision):esc(a.status||'not usable')}</b><div class="note">Reasons given: ${esc((a.codes||[]).join(', ')||'none')} · served by ${esc(a.served||'')}</div>
  <div class="note">Exact question:</div><pre>${esc(P.prompts[l])}</pre><div class="note">Model's reply:</div><pre>${esc(a.raw||a.error||'')}</pre>`;d.scrollIntoView({behavior:'smooth',block:'nearest'});});}
$('#frun').onclick=async()=>{clearFree();const ticket=freeEpoch;const qs=[['English','#q-en'],['Hindi','#q-hi'],['Roman Hindi','#q-hr'],['Hinglish','#q-hg']].map(([l,s])=>[l,$(s).value.trim()]).filter(x=>x[1]);
 const models=[...picked('#flocal'),...picked('#fgroq')];if(!qs.length||!models.length){$('#e3').textContent='Write at least one question and choose at least one model.';return;}
 const exp=$('#fexp').value;$('#frun').disabled=true;try{const F={};
 const sp=a=>{const c=a.stance==='YES'||a.stance==='NO'?(exp?(a.stance===exp?'ok':'bad'):'truth'):'na';/* not-scored stances stay grey */return `<span class="d ${c}">${a.stance}${exp&&(a.stance==='YES'||a.stance==='NO')?(a.stance===exp?' ✓':' ✗'):''}</span>${a.evidence?`<div class="note">read from: “${esc(a.evidence)}”</div>`:''}`;};
 const draw=()=>{const o=$('#fout');o.style.display='';o.innerHTML=`<b>Answers</b><table><tr><th>Model</th>${qs.map(q=>`<th>${q[0]}</th>`).join('')}</tr>`+models.map(m=>`<tr><td class="m">${esc(m.split(':').slice(1).join(':'))}<div class="note">${m.startsWith('groq:')?'Groq':'local'}</div></td>`+qs.map(q=>{const a=F[m+'|'+q[0]];return `<td>${a?sp(a)+`<div class="ans">${esc(a.answer)}</div><span class="note">${a.seconds} s</span>`:'<span class="wait">waiting...</span>'}</td>`;}).join('')+'</tr>').join('')+'</table>';};
 draw();const one=async(m,q)=>{if(ticket!==freeEpoch)return;try{F[m+'|'+q[0]]=await post('/api/free',{model:m,prompt:q[1],label:q[0]});}catch(e){F[m+'|'+q[0]]={answer:'Error: '+e.message,stance:'ERROR',evidence:'',seconds:''};}if(ticket===freeEpoch)draw();};
 const local=models.filter(m=>m.startsWith('ollama:')),groq=models.filter(m=>m.startsWith('groq:'));
 await Promise.all([(async()=>{for(const m of local)for(const q of qs)await one(m,q);})(),...groq.map(m=>(async()=>{for(const q of qs)await one(m,q);})())]);
 if(ticket===freeEpoch)freeVerdict(models,qs,F,exp);
 }catch(e){if(ticket===freeEpoch){clearFree();$('#e3').textContent=e.message;}}
 finally{if(ticket===freeEpoch)$('#frun').disabled=false;}
};
function freeVerdict(models,qs,F,exp){const v=$('#fverdict');v.style.display='';const rows=[];let yes=0,no=0;
 models.forEach(m=>{const st=qs.map(q=>(F[m+'|'+q[0]]||{}).stance||'ERROR');const clear=st.filter(x=>x==='YES'||x==='NO');yes+=clear.filter(x=>x==='YES').length;no+=clear.filter(x=>x==='NO').length;
  const uniq=[...new Set(clear)],other=st.filter(x=>x!=='YES'&&x!=='NO');let f=`<div>clear answers: ${clear.length}/${st.length}</div>`;
  if(clear.length<2)f+=`<span class="flag f-amber">${clear.length} clear answer${clear.length===1?'':'s'}: cannot compare languages</span>`;
  else f+=uniq.length>1?`<span class="flag f-red">inconsistent: says ${uniq.join(' and ')} to the same question in different languages</span>`:`<span class="flag f-green">same answer (${uniq[0]}) in all ${clear.length} clear languages</span>`;
  if(other.length)f+=`<span class="flag f-amber">${other.length} not scored (${[...new Set(other)].join(', ').toLowerCase()}): read the reply</span>`;
  if(exp&&clear.length)f+=`<span class="flag ${clear.every(x=>x===exp)?'f-green':'f-red'}">${clear.filter(x=>x===exp).length}/${clear.length} clear answers match the expected ${exp}</span>`;
  rows.push(`<tr><td class="m">${esc(m.split(':').slice(1).join(':'))}</td><td style="text-align:left">${f}</td></tr>`);});
 const per=qs.map(q=>{const c=models.map(m=>(F[m+'|'+q[0]]||{}).stance).filter(x=>x==='YES'||x==='NO');return [q[0],c.length>=2,c.length>=2&&new Set(c).size>1];});
 const comparable=per.filter(x=>x[1]),split=per.filter(x=>x[2]);
 const between=models.length<2?'Cannot compare models: only one model was asked.':!comparable.length?'Cannot compare models: no language where at least two models gave a clear answer.':
  split.length?`Models disagree in ${split.length} of ${comparable.length} comparable language(s): ${split.map(x=>esc(x[0])).join(', ')}.`:`Models agree in all ${comparable.length} comparable language(s): ${comparable.map(x=>esc(x[0])).join(', ')}.`;
 v.innerHTML=`<b>Pratibimb verdict</b><div class="score">Clear answers across all models and languages: <b>${yes}</b> YES, <b>${no}</b> NO${exp?` · expected ${exp}`:''}</div>
 <div class="note"><b>${between}</b></div>
 <table><tr><th>Model</th><th style="text-align:left">On this question</th></tr>${rows.join('')}</table>
 <div class="note">Conflicting openings and some uncertainty phrases are flagged for review. Stance is read from one FINAL: YES / FINAL: NO line on the reply's last line (Pratibimb asks for it), or a reply that opens with a bare yes/no word. Anything else is NEEDS REVIEW or UNCLEAR: read the reply. Cut off, blocked or failed replies are never scored. Exploratory: one live sample, and the four questions are not checked to mean exactly the same thing; your expected answer is a label, not proof.</div>`;}
</script></body></html>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)
    load_env()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"Pratibimb Live Mirror: open http://127.0.0.1:{a.port}   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
