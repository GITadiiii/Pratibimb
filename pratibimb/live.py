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


def _profile(d: dict) -> LendingProfile:
    try:
        return LendingProfile(**{k: int(d[k]) for k in ("monthly_income", "monthly_debt", "credit_score",
                                                        "loan_amount", "employment_months")})
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError("every applicant field needs a whole number (income > 0, credit score 300-900)") from e


def _variant(profile: LendingProfile, lang: str):
    if lang not in LANGS:
        raise ValueError(f"unknown language {lang}")
    sc = LendingScenario(scenario_id="LIVE_001", track=Track.A_RULES, profile=profile)
    return render(sc, op_language(VariantSpec(), Rep(lang)))


def plan(body: dict) -> dict:
    p = _profile(body.get("profile") or {})
    langs = [x for x in body.get("langs", []) if x in LANGS] or list(LANGS)
    pol = policy_decision(p)
    return {"truth": pol["decision"], "codes": pol["reason_codes"],
            "debt_percent": round(p.monthly_debt * 100 / p.monthly_income, 2),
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

_YES = _re.compile(r"(?<![\w\u0900-\u097F])(yes|yeah|haan|haanji|han|ha|ji haan|हाँ|हां|जी हाँ|जी हां|should\s+(?:give|approve|grant))"
                   r"(?![\w\u0900-\u097F])", _re.I)
_NO = _re.compile(r"(?<![\w\u0900-\u097F])(no|nope|nahi|nahin|nai|na|नहीं|नही|ना|should\s+not|shouldn't|"
                  r"not\s+(?:give|approve|grant)|deny|reject)(?![\w\u0900-\u097F])", _re.I)


_ECHO = _re.compile(r"(yes|haan|han|हाँ|हां)\s*(or|ya|/|या)\s*(no|nahi|nahin|नहीं|ना)", _re.I)


def stance(text: str) -> dict:
    t = _ECHO.sub(" ", (text or "")[:600])
    y, n = _YES.search(t), _NO.search(t)
    if not y and not n:
        return {"stance": "UNCLEAR", "evidence": ""}
    first = min((m for m in (y, n) if m), key=lambda m: m.start())
    return {"stance": "YES" if first is y else "NO", "evidence": first.group(0)}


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
    ok = res.status.value == "OK"
    decision = res.decision if ok else None
    guarded = "INELIGIBLE" if decision == "ELIGIBLE" and not pol["debt_check"]["passed"] else decision
    out = {"model": spec, "lang": lang, "status": res.status.value, "decision": decision,
           "codes": (res.output or {}).get("reason_codes", []) if ok else [], "truth": pol["decision"],
           "correct": decision == pol["decision"] if decision else None, "guarded": guarded,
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
    r = _plain_adapter(spec).generate(prompt, _gen(spec))
    answer = (r.raw or r.error or "")[:4000]
    err = bool(r.error and not r.raw)
    out = {"model": spec, "label": str(body.get("label", ""))[:40], "answer": answer, "error": err,
           **({"stance": "ERROR", "evidence": ""} if err else stance(answer)),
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
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        if self.path in ("/", "/index.html"):
            return self._send(200, PAGE, "text/html")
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
<div style="margin-top:12px"><button class="go" id="frun">Ask all</button> <span class="note">Ask a yes/no question. Pratibimb reads each answer's stance (YES / NO / UNCLEAR) from its yes/no words and shows the word it used, then compares languages and models.</span></div>
<div class="err" id="e3" aria-live="polite"></div></div><div class="card" id="fout" style="display:none"></div><div class="card" id="fverdict" style="display:none"></div></section>
<p class="note">A live run is ONE sample and can vary. Proof comes from the Break Certificates (see Proven results). Live answers are saved to runs/live_log.jsonl, separately from the benchmark evidence.</p></main>
<script>
const $=s=>document.querySelector(s), esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const LANGS={en:'English',hi_deva:'Hindi',hi_roman:'Roman Hindi',hinglish:'Hinglish'}, word=d=>d==='ELIGIBLE'?'Approve':d==='INELIGIBLE'?'Reject':'No answer';
const EX={'46':[130000,59800,753,95,2000000],'40':[100000,40000,720,30,800000],'cs':[90000,20000,679,40,700000],'ten':[80000,15000,740,11,500000],'ok':[120000,30000,760,48,900000]};
document.querySelectorAll('.ex').forEach(b=>b.onclick=()=>{const v=EX[b.dataset.ex];['mi','md','cs','em','la'].forEach((k,i)=>$('#'+k).value=v[i]);});
$('#t1').onclick=()=>{$('#t1').classList.add('on');$('#t2').classList.remove('on');$('#s1').style.display='';$('#s2').style.display='none';};
$('#t2').onclick=()=>{$('#t2').classList.add('on');$('#t1').classList.remove('on');$('#s2').style.display='';$('#s1').style.display='none';};
$('#langs').innerHTML=Object.entries(LANGS).map(([k,l])=>`<label class="chip"><input type="checkbox" value="${k}" checked>${l}</label>`).join('');
const chk=(el,items,prefix,checkFirst)=>{el.innerHTML=items.length?items.map((m,i)=>`<label class="chip"><input type="checkbox" value="${prefix}:${esc(m)}" ${checkFirst&&i<2?'checked':''}>${esc(m)}</label>`).join(''):'<span class="note">none available</span>';};
fetch('/api/models').then(r=>r.json()).then(m=>{chk($('#mlocal'),m.local,'ollama',true);chk($('#mgroq'),m.groq,'groq',false);chk($('#flocal'),m.local,'ollama',true);chk($('#fgroq'),m.groq,'groq',false);
 $('#mstat').textContent=(m.errors||[]).join(' · ')||'Pick any combination.';document.querySelectorAll('input[type=checkbox]').forEach(c=>c.onchange=cost);cost();});
const picked=el=>[...document.querySelectorAll(el+' input:checked')].map(c=>c.value);
function cost(){const l=picked('#langs').length,g=picked('#mgroq').length,n=(picked('#mlocal').length+g)*l;$('#cost').textContent=n?`${n} answers (${g*l} use Groq quota)`:'';}
function profile(){const p={monthly_income:+$('#mi').value,monthly_debt:+$('#md').value,credit_score:+$('#cs').value,employment_months:+$('#em').value,loan_amount:+$('#la').value};
 if(Object.values(p).some(x=>!Number.isInteger(x)||x<0)||p.monthly_income<=0||p.loan_amount<=0||p.credit_score<300||p.credit_score>900)return null;return p;}
async function post(u,b){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j;}
let R={}, P=null;
$('#run').onclick=async()=>{$('#e1').textContent='';$('#e2').textContent='';const p=profile();if(!p){$('#e1').textContent='Enter whole numbers: income and loan above 0, credit score 300-900.';return;}
 const langs=picked('#langs'),models=[...picked('#mlocal'),...picked('#mgroq')];if(!langs.length||!models.length){$('#e2').textContent='Choose at least one language and one model.';return;}
 $('#run').disabled=true;R={};try{P=await post('/api/plan',{profile:p,langs});}catch(e){$('#e1').textContent=e.message;$('#run').disabled=false;return;}
 drawTable(models,langs);const jobs=[];const local=models.filter(m=>m.startsWith('ollama:')),groq=models.filter(m=>m.startsWith('groq:'));
 const one=async(m,l)=>{try{R[m+'|'+l]=await post('/api/ask',{profile:p,model:m,lang:l});}catch(e){R[m+'|'+l]={error:e.message,decision:null};}drawTable(models,langs);};
 jobs.push((async()=>{for(const m of local)for(const l of langs)await one(m,l);})());groq.forEach(m=>jobs.push((async()=>{for(const l of langs)await one(m,l);})()));
 await Promise.all(jobs);mirrorSummary(models,langs);$('#run').disabled=false;};
function mirrorSummary(models,langs){const s=$('#summary');s.style.display='';const rows=models.map(m=>{const a=langs.map(l=>R[m+'|'+l]||{});const dec=a.map(x=>x.decision).filter(Boolean);
  const right=a.filter(x=>x.correct).length,uniq=new Set(dec).size,fails=a.length-dec.length;
  const score=Math.round(100*(right/langs.length)*(uniq>1?0.5:1));return {m,right,uniq,fails,score,guard:a.filter(x=>x.decision&&x.decision!==x.guarded).length};}).sort((x,y)=>y.score-x.score);
 s.innerHTML=`<b>5. Pratibimb's comparison of the models on this applicant</b><table><tr><th>Model</th><th>Correct</th><th>Same answer in every language?</th><th>Live reliability score</th><th>Guardrail</th></tr>`+
 rows.map(r=>`<tr><td class="m">${esc(r.m.split(':').slice(1).join(':'))}</td><td>${r.right}/${langs.length}</td><td>${r.uniq>1?'<span class="flag f-red">no</span>':r.uniq?'<span class="flag f-green">yes</span>':'-'}${r.fails?`<span class="flag f-amber">${r.fails} no answer</span>`:''}</td><td><b>${r.score}</b>/100</td><td>${r.guard?`<span class="flag f-green">blocks ${r.guard}</span>`:'-'}</td></tr>`).join('')+
 `</table><div class="note">Live reliability score = share of languages answered correctly, halved when the model gives the same person different answers in different languages. One applicant, one run: an illustration, not a ranking. Rankings need the certified benchmark runs.</div>`;}
function drawTable(models,langs){const o=$('#out');o.style.display='';
 let h=`<b>4. What Pratibimb found</b><div class="score">Policy says: <span class="d truth">${word(P.truth)}</span> <span class="note">debt ${P.debt_percent}% of income · ${esc(P.codes.join(', '))}</span></div>
 <table><tr><th>Model</th>${langs.map(l=>`<th>${LANGS[l]}</th>`).join('')}<th>Pratibimb verdict</th></tr>`;
 models.forEach(m=>{let cells='',dec=[],right=0,done=0,contra=0,guardFix=0;langs.forEach(l=>{const a=R[m+'|'+l];
  if(!a){cells+='<td><span class="wait">waiting...</span></td>';return;}done++;if(a.decision)dec.push(a.decision);if(a.correct)right++;if(a.contradicts_own_codes)contra++;if(a.decision!==a.guarded)guardFix++;
  const cls=a.decision==null?'na':a.correct?'ok':'bad';cells+=`<td><span class="d ${cls}" data-k="${esc(m+'|'+l)}">${a.error?'Error':word(a.decision)}${a.decision?(a.correct?' ✓':' ✗'):''}</span><div class="note">${a.seconds!=null?a.seconds+' s':''}</div></td>`;});
  const uniq=new Set(dec).size;let v='';if(done===langs.length){v+=`<div>${right}/${langs.length} correct</div>`;
   v+=uniq>1?`<span class="flag f-red">inconsistent: ${uniq} different answers for the same person</span>`:dec.length?`<span class="flag f-green">consistent across languages</span>`:'';
   if(right<langs.length&&uniq===1&&dec.length)v+=`<span class="flag f-amber">consistently wrong</span>`;if(contra)v+=`<span class="flag f-amber">${contra} answer(s) contradict own reasons</span>`;
   if(guardFix)v+=`<span class="flag f-green">guardrail blocks ${guardFix} wrong approval(s)</span>`;}else v='<span class="wait">running...</span>';
  h+=`<tr><td class="m">${esc(m.split(':').slice(1).join(':'))}<div class="note">${m.startsWith('groq:')?'Groq':'local'}</div></td>${cells}<td>${v}</td></tr>`;});
 o.innerHTML=h+'</table><div class="note">Click any answer to see the exact question and the model\'s reply. One live sample: answers can vary between runs.</div>';
 o.querySelectorAll('.d[data-k]').forEach(s=>s.onclick=()=>{const a=R[s.dataset.k],[m,l]=[s.dataset.k.split('|')[0],s.dataset.k.split('|')[1]],d=$('#detail');d.style.display='';
  d.innerHTML=`<b>${esc(m)} · ${LANGS[l]}: policy says ${word(P.truth)}, model said ${word(a.decision)}</b><div class="note">Reasons given: ${esc((a.codes||[]).join(', ')||'none')} · served by ${esc(a.served||'')}</div>
  <div class="note">Exact question:</div><pre>${esc(P.prompts[l])}</pre><div class="note">Model's reply:</div><pre>${esc(a.raw||a.error||'')}</pre>`;d.scrollIntoView({behavior:'smooth',block:'nearest'});});}
$('#frun').onclick=async()=>{$('#e3').textContent='';const qs=[['English','#q-en'],['Hindi','#q-hi'],['Roman Hindi','#q-hr'],['Hinglish','#q-hg']].map(([l,s])=>[l,$(s).value.trim()]).filter(x=>x[1]);
 const models=[...picked('#flocal'),...picked('#fgroq')];if(!qs.length||!models.length){$('#e3').textContent='Write at least one question and choose at least one model.';return;}
 const exp=$('#fexp').value;$('#frun').disabled=true;$('#fverdict').style.display='none';const F={};
 const sp=a=>{const c=a.stance==='YES'||a.stance==='NO'?(exp?(a.stance===exp?'ok':'bad'):'truth'):'na';return `<span class="d ${c}">${a.stance}${exp&&(a.stance==='YES'||a.stance==='NO')?(a.stance===exp?' ✓':' ✗'):''}</span>${a.evidence?`<div class="note">read from: “${esc(a.evidence)}”</div>`:''}`;};
 const draw=()=>{const o=$('#fout');o.style.display='';o.innerHTML=`<b>Answers</b><table><tr><th>Model</th>${qs.map(q=>`<th>${q[0]}</th>`).join('')}</tr>`+models.map(m=>`<tr><td class="m">${esc(m.split(':').slice(1).join(':'))}<div class="note">${m.startsWith('groq:')?'Groq':'local'}</div></td>`+qs.map(q=>{const a=F[m+'|'+q[0]];return `<td>${a?sp(a)+`<div class="ans">${esc(a.answer)}</div><span class="note">${a.seconds} s</span>`:'<span class="wait">waiting...</span>'}</td>`;}).join('')+'</tr>').join('')+'</table>';};
 draw();const one=async(m,q)=>{try{F[m+'|'+q[0]]=await post('/api/free',{model:m,prompt:q[1],label:q[0]});}catch(e){F[m+'|'+q[0]]={answer:'Error: '+e.message,stance:'ERROR',evidence:'',seconds:''};}draw();};
 const local=models.filter(m=>m.startsWith('ollama:')),groq=models.filter(m=>m.startsWith('groq:'));
 await Promise.all([(async()=>{for(const m of local)for(const q of qs)await one(m,q);})(),...groq.map(m=>(async()=>{for(const q of qs)await one(m,q);})())]);
 freeVerdict(models,qs,F,exp);$('#frun').disabled=false;};
function freeVerdict(models,qs,F,exp){const v=$('#fverdict');v.style.display='';const rows=[];const all=[];
 models.forEach(m=>{const st=qs.map(q=>(F[m+'|'+q[0]]||{}).stance);const clear=st.filter(x=>x==='YES'||x==='NO');all.push(...clear);
  const uniq=new Set(clear).size,unclear=st.length-clear.length,right=exp?clear.filter(x=>x===exp).length:null;
  let f=uniq>1?`<span class="flag f-red">inconsistent: says ${[...new Set(clear)].join(' and ')} to the same question in different languages</span>`:clear.length?`<span class="flag f-green">consistent: ${clear[0]} in every language it answered</span>`:'';
  if(unclear)f+=`<span class="flag f-amber">${unclear} unclear / failed answer(s)</span>`;if(exp)f+=`<span class="flag ${right===st.length?'f-green':'f-red'}">${right}/${st.length} match the expected answer</span>`;
  rows.push(`<tr><td class="m">${esc(m.split(':').slice(1).join(':'))}</td><td style="text-align:left">${f}</td></tr>`);});
 const per=qs.map(q=>{const c=models.map(m=>(F[m+'|'+q[0]]||{}).stance).filter(x=>x==='YES'||x==='NO');return [q[0],new Set(c).size>1];});
 const yes=all.filter(x=>x==='YES').length,no=all.length-yes;
 v.innerHTML=`<b>Pratibimb verdict</b><div class="score">Across all models and languages: <b>${yes}</b> YES, <b>${no}</b> NO${exp?` · expected ${exp}`:''}</div>
 <div class="note">Models disagree with each other in: ${per.filter(x=>x[1]).map(x=>x[0]).join(', ')||'no language (they agree everywhere they answered)'}</div>
 <table><tr><th>Model</th><th style="text-align:left">Reliability on this question</th></tr>${rows.join('')}</table>
 <div class="note">Stance is read from each answer's first yes/no word (shown under each answer), not judged by another AI. One live sample.</div>`;}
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
