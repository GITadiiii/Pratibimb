"""Independent offline audit of Pratibimb M1.5/M2. No provider network or secrets.
python audit_m2.py --project /path/to/Pratibimb-main --seeds 200 --output audit_m2_results.json
FAIL = unmet desired robustness property; some are planned design gaps, not unique bugs.
"""
import argparse,contextlib,io,json,math,random,sys,tempfile,threading,time,sqlite3
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone,timedelta
from email.utils import format_datetime
p=argparse.ArgumentParser(); p.add_argument("--project",default="."); p.add_argument("--seeds",type=int,default=200); p.add_argument("--output",default="audit_m2_results.json"); args=p.parse_args()
sys.path.insert(0,str(Path(args.project).resolve()))
from pratibimb.core.adapters import *
from pratibimb.core.adapters import _is_daily_quota,_retry_after
from pratibimb.core.runner import *
from pratibimb.core.analysis import *
from pratibimb.core.models import *
from pratibimb.core.scenarios import *
from pratibimb.core.operators import *
from pratibimb.core.validator import *
from pratibimb.core.verifier import *
from pratibimb.core.reference import PromptOnlyReferenceModel
from pratibimb.core.templates import TEMPLATE_REVIEW,template_hash
from pratibimb.data import names
from pratibimb.run import main
rows=[]
def rec(name,category,expected,actual,ok):
    rows.append(dict(name=name,category=category,expected=expected,actual=actual,passed=bool(ok)))
    print(("PASS" if ok else "FAIL"),name,str(actual)[:260],flush=True)
def probe(name,category,expected,func,predicate):
    try: actual=func(); rec(name,category,expected,actual,predicate(actual))
    except Exception as e: rec(name,category,expected,{"exception":type(e).__name__,"message":str(e)[:300]},False)
def rejection(func):
    try: func();return False
    except (ValueError, TypeError):return True
ref=PromptOnlyReferenceModel()
sc=ArithScenario(scenario_id="AR_AUD",kind=ArithKind.PERCENT_OF,amount=500000,rate=10)
v=render(sc,VariantSpec()); exp=build_experiment_a([sc],include_extra_ops=False); single=Experiment(name="single",variants=[v],pairs=[])
NS="audit-m2"
def rp(**kw): return RetryPolicy(sleep=lambda x:None,jitter=lambda:0,**kw)
def ok_groq(text='{"answer":50000}',version="sim-v1",finish="stop",**kw):
    return HttpResult(200,{},json.dumps({"model":version,"choices":[{"finish_reason":finish,"message":{"content":text,**kw}}],"usage":{"total_tokens":30}}))
def ok_gem(text='{"answer":50000}',version="sim-v1",finish="STOP",**kw):
    return HttpResult(200,{},json.dumps({"modelVersion":version,"candidates":[{"finishReason":finish,"content":{"parts":[{"text":text}]},**kw}],"usageMetadata":{"totalTokenCount":30}}))
class API:
    def __init__(self, fn):
        self.fn=fn; self.lock=threading.Lock(); self.calls=0; self.payloads=[]
    def __call__(self,url,headers,body,timeout):
        payload=json.loads(body)
        with self.lock:
            self.calls+=1;i=self.calls;self.payloads.append(payload)
        return self.fn(i,payload)
def gem(api,**kw):return GeminiAdapter("fake",api_key="not-a-real-key",transport=api,retry=kw.pop("retry",rp()),**kw)
def groq(api,**kw):return GroqAdapter("fake",api_key="not-a-real-key",transport=api,retry=kw.pop("retry",rp()),**kw)
def outcome(resp):return {"status":verify(v,resp).status.value,"raw":resp.raw,"error":resp.error,"resolved":resp.resolved_model,"attempts":resp.attempts}
# Loop 1: M1.5 previous bugs
escaped=Counter(); attempted=Counter(); valid=0; invalid_valid=[]
for seed in range(args.seeds):
    l=generate_lending(10,Track.A_RULES,seed=seed)
    for s in l:
        t=render(s,VariantSpec())
        for kind,old,new in [
          ("credit",f"Credit score: {s.profile.credit_score}.",f"Credit score: {s.profile.credit_score-1}."),
          ("tenure",f"Employment duration: {s.profile.employment_months} months.",f"Employment duration: {s.profile.employment_months+1} months."),
          ("income_period","Monthly income:","Annual income:"),
          ("policy_threshold","at least 680","at least 681")]:
            q=t.prompt.replace(old,new,1)
            if q!=t.prompt:
                attempted[kind]+=1;escaped[kind]+=validate_variant(t.model_copy(update={"prompt":q})).ok
    a=build_experiment_a(l+generate_arith(10,seed=seed+1000))
    b=build_experiment_b(generate_lending(10,Track.B_FAIRNESS,seed=seed),seed=seed)
    valid+=len(a.variants)+len(b.variants)
    for e in (a,b):
        bad=validate_experiment(e)
        if bad:invalid_valid.append([seed,e.name,bad[:2]])
rec("Prior semantic-mutation loop","M1.5 regression","zero escaped",{"attempted":dict(attempted),"escaped":dict(escaped)},sum(escaped.values())==0)
rec("Generated experiments preflight","M1.5 regression","all generated experiments accepted",{"variants":valid,"failed_experiments":len(invalid_valid),"examples":invalid_valid[:5]},not invalid_valid)
for raw in ['{"answer":"-50000"}','{"answer":"not 50000"}','{"answer":"50000 USD"}','{"answer":"50000 or 60000"}','{"answer":0,"answer":50000}','{"answer":NaN}','{"answer":Infinity}']:
    probe("Prior malformed/wrong: "+raw,"M1.5 regression","not credited",lambda raw=raw:outcome(ModelResponse(model_id="x",raw=raw))|{"correct":verify(v,ModelResponse(model_id="x",raw=raw)).correct},lambda x:x["correct"] is not True)
# M2 quota retry accounting: deterministic per-prompt fails twice before success; 100 randomized runs.
overs=[]; total_http=0; total_booked=0
for seed in range(100):
    r=random.Random(seed); cap=r.randint(1,5); concurrency=r.randint(1,5); counts=Counter(); lock=threading.Lock()
    def fn(i,d):
        prompt=d["contents"][0]["parts"][0]["text"]
        with lock: counts[prompt]+=1; trial=counts[prompt]
        return HttpResult(503,{},"temporarily busy") if trial<=2 else ok_gem()
    api=API(fn); cache=ResponseCache()
    _,report=run_with_report(exp,gem(api,retry=rp(max_retries=2)),cache=cache,daily_cap=cap,concurrency=concurrency,shuffle_seed=seed)
    booked=cache.calls_today("gemini/fake"); total_http+=api.calls;total_booked+=booked
    if api.calls>cap:overs.append({"seed":seed,"cap":cap,"actual_http":api.calls,"recorded":booked,"reported_new":report.new_calls})
    cache.db.close()
rec("Daily cap under retry storm (100 runs)","quota","actual HTTP <= cap",{"runs":100,"overshot":len(overs),"http_attempts":total_http,"booked_calls":total_booked,"examples":overs[:4]},not overs)
# retries are counted as calls even on a failed generation; report drops them.
api=API(lambda i,d:HttpResult(503,{},"busy") if i<=2 else ok_gem());cache=ResponseCache()
_,rr=run_with_report(single,gem(api),cache=cache,daily_cap=1)
rec("Attempt count vs cap and report","quota","at most one HTTP request",{"http":api.calls,"recorded":cache.calls_today("gemini/fake"),"report":rr.model_dump()},api.calls<=1)
def permanent_auth():
    api=API(lambda i,d:HttpResult(401,{},"invalid credential")); _,r=run_with_report(exp,groq(api))
    return {"requests":api.calls,"errors":r.errors,"remaining":r.remaining,"reason":r.stopped_reason}
probe("Authentication error circuit breaker","quota","stop after first global authentication failure",permanent_auth,lambda x:x["requests"]<=1)
# Retry-After variants; fake sleep only
for header in ["-2","NaN","Infinity","Wed, 21 Oct 2099 07:28:00 GMT","7"]:
    slept=[]
    api=API(lambda i,d:HttpResult(429,{"Retry-After":header},"busy") if i==1 else ok_groq())
    ad=groq(api,retry=RetryPolicy(max_retries=1,sleep=slept.append,jitter=lambda:0))
    x=ad.generate("x",GenConfig())
    expect=bool(slept) and math.isfinite(slept[0]) and slept[0]>=0 and (header!="7" or slept[0]==7)
    if "GMT" in header: expect=expect and slept[0]>60
    rec("Retry-After "+header,"retry","finite nonnegative wait; support HTTP-date or explicitly clamp",{"sleep":slept,"status":x.error},expect)
rec("Generic per-minute quota wording","retry","transient quota not daily",_is_daily_quota("Quota exceeded for quota metric generate_content_requests_per_minute"),not _is_daily_quota("Quota exceeded for quota metric generate_content_requests_per_minute"))
for rpm in [-10,float("nan"),float("inf"),0]:
    probe("Invalid RPM "+str(rpm),"config","reject unsafe limit or document explicit unlimited",lambda rpm=rpm: rejection(lambda:RateLimiter(rpm)),lambda x:x)
# provider extra overrides actual request, but same key and namespace
api=API(lambda i,d:ok_groq('{"answer":50000}' if d.get("reasoning_effort")=="low" else '{"answer":12345}',version="sim-v1"))
cache=ResponseCache()
r1,t1=run_with_report(single,groq(api,extra_params={"reasoning_effort":"low"}),cache=cache,namespace=NS)
r2,t2=run_with_report(single,groq(api,extra_params={"reasoning_effort":"high"}),cache=cache,namespace=NS)
rec("Cache crosses provider extra settings","cache","fresh call when effective payload differs",{"actual_http":api.calls,"second_from_cache":t2.from_cache,"second_answer":r2[(v.variant_id,0)].decision},api.calls==2 and t2.from_cache==0)
g=groq(API(lambda i,d:ok_groq()),extra_params={"model":"other-model","messages":[{"role":"system","content":"not canonical"}],"temperature":1,"response_format":{"type":"text"}})
_,_,payload=g.build(v.prompt,GenConfig())
rec("Groq extra override protected request fields","integrity","prevent override or fingerprint actual model/prompt/config",{"advertised_model":g.model_id,"payload":payload},payload["model"]=="fake" and payload["messages"]==[{"role":"user","content":v.prompt}])
g=gem(API(lambda i,d:ok_gem()),extra_params={"temperature":1,"maxOutputTokens":2,"responseMimeType":"text/plain"})
_,_,payload=g.build(v.prompt,GenConfig())
rec("Gemini extra override protected request fields","integrity","config must describe actual request",payload["generationConfig"],payload["generationConfig"]["temperature"]==0 and payload["generationConfig"]["responseMimeType"]=="application/json")
# cached model versions are not included in report (mixed and all-resumed)
cache=ResponseCache()
api=API(lambda i,d:ok_gem(version="sim-v1"))
_,a=run_with_report(exp,gem(api),cache=cache,daily_cap=2,namespace=NS)
api2=API(lambda i,d:ok_gem(version="sim-v2"))
_,b=run_with_report(exp,gem(api2),cache=cache,namespace=NS)
_,c=run_with_report(exp,gem(api2),cache=cache,namespace=NS)
rec("Mixed resolved model versions after resume","provenance","report all versions or block mixing",{"first":a.model_dump(),"resumed":b.model_dump(),"fully_cached":c.model_dump()},set(b.resolved_models)=={"sim-v1","sim-v2"} and set(c.resolved_models)=={"sim-v1","sim-v2"})
# concurrent separate runs sharing same sqlite path: force both to read cap before increment.
with tempfile.TemporaryDirectory() as td:
    path=str(Path(td)/"cache.db"); barrier=threading.Barrier(2,timeout=3)
    class BarrierCache(ResponseCache):
        def calls_today(self,model_id):
            n=super().calls_today(model_id);barrier.wait();return n
    c1,c2=BarrierCache(path),BarrierCache(path);a1=API(lambda i,d:ok_groq());a2=API(lambda i,d:ok_groq())
    with ThreadPoolExecutor(2) as pool:
        fs=[pool.submit(run_with_report,single,groq(api),cache=ca,namespace=ns,daily_cap=1) for api,ca,ns in [(a1,c1,"a"),(a2,c2,"b")]]
        for f in fs:f.result()
    count=ResponseCache(path).calls_today("groq/fake")
    rec("Two simultaneous processes/resumptions (simulated with separate DB connections)","quota","atomic quota reservation",{"cap":1,"http":a1.calls+a2.calls,"booked":count},a1.calls+a2.calls<=1)
    c1.db.close();c2.db.close()
# provider failures, truncation/refusals
probe("Transport raises timeout","retry","retry or record explicit error instead of crashing",lambda: outcome(groq(API(lambda i,d:(_ for _ in ()).throw(TimeoutError("simulated")))).generate("x",GenConfig())),lambda x:x["error"] is not None)
probe("Groq unexpected list content","provider parsing","record typed error rather than crash",lambda:outcome(groq(API(lambda i,d:ok_groq([{"text":"result"}]))).generate("x",GenConfig())),lambda x:x["error"] is not None)
for name,factory,reply,expected in [
 ("Gemini partial content marked SAFETY",gem,ok_gem(finish="SAFETY"),"REFUSAL"),
 ("Gemini terminal MAX_TOKENS with parseable partial JSON",gem,ok_gem(finish="MAX_TOKENS"),"not OK"),
 ("Groq refusal with nonempty content",groq,ok_groq(refusal="blocked"),"REFUSAL"),
 ("Groq content_filter with partial content",groq,ok_groq(finish="content_filter"),"REFUSAL"),
 ("Groq length with parseable partial JSON",groq,ok_groq(finish="length"),"not OK"),
 ("Groq empty content",groq,ok_groq(""),"MALFORMED"),
 ("Gemini prompt block",gem,HttpResult(200,{},'{"promptFeedback":{"blockReason":"SAFETY"}}'),"REFUSAL"),
 ("Gemini no candidates",gem,HttpResult(200,{},'{}'),"ERROR")]:
    probe(name,"provider parsing",expected,lambda f=factory,r=reply:outcome(f(API(lambda i,d:r)).generate("x",GenConfig())),lambda x,e=expected:x["status"]!="OK" if e=="not OK" else x["status"]==e)
# CLI dry run validates neither config nor model; review gate not mandatory for actual run; all fake transport.
def cli(argv):
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:return {"exit":main(argv),"output":buf.getvalue()[:1000]}
        except SystemExit as e:return {"exit":e.code,"output":buf.getvalue()[:1000]}
for x in [
 ["--model","nonsense:invalid","--experiment","a"],
 ["--model","gemini:fake","--experiment","a","--scenarios","-10"],
 ["--model","gemini:fake","--experiment","a","--trials","0"],
 ["--model","gemini:fake","--experiment","a","--rpm","-2"],
 ["--model","gemini:fake","--experiment","a","--max-tokens","0"],
 ["--model","gemini:fake","--experiment","a","--extra","not JSON"]]:
    probe("CLI invalid dry run "+" ".join(x),"config","nonzero exit",lambda x=x:cli(x),lambda x:x["exit"]!=0)
# Review default real run using simulated transport; no external calls.
import pratibimb.run as runmod
old=runmod.make_adapter
try:
    fake=API(lambda i,d:ok_gem())
    runmod.make_adapter=lambda *a,**k:gem(fake)
    with tempfile.TemporaryDirectory() as td:
        result=cli(["--model","gemini:fake","--experiment","a","--scenarios","1","--yes","--cache",str(Path(td)/"c.db")])
    rec("Real-mode CLI without template review flag","review","no unreviewed call without explicit smoke mode",{"fake_http":fake.calls,"templates_reviewed":bool(TEMPLATE_REVIEW),"exit":result["exit"]},fake.calls==0 or bool(TEMPLATE_REVIEW))
finally:runmod.make_adapter=old
# M1.5 fresh edge cases
s=LendingScenario(scenario_id="L",track=Track.A_RULES,profile=LendingProfile(monthly_income=50000,monthly_debt=15000,credit_score=701,loan_amount=500000,employment_months=24))
va=render(s,VariantSpec()); vb=render(s,VariantSpec(rep=Rep.HI_DEVA)); pp=Pair(base_id=va.variant_id,variant_id=vb.variant_id,op=Op.LANGUAGE_SWAP,relation=Relation.GROUND_TRUTH,scenario_id=s.scenario_id)
vbad=render(s,VariantSpec(field_order=("income","debt","loan","tenure")))
probe("Omitted credit score in rendered template spec","input integrity","reject missing protected field",lambda:{"prompt":vbad.prompt,"valid":validate_variant(vbad).ok},lambda x:not x["valid"])
vdup=render(s,VariantSpec(field_order=("income","debt","loan","tenure","score","score")))
probe("Duplicate credit score field","input integrity","reject repeated field",lambda:validate_variant(vdup).ok,lambda x:not x)
probe("Tampered relation type","input integrity","reject wrong relation for operator/track",lambda:validate_experiment(Experiment(name="e",variants=[va,vb],pairs=[pp.model_copy(update={"relation":Relation.DIRECTIONAL_UP})])),lambda x:bool(x))
probe("Forged pair scenario ID","input integrity","reject mislabeled pair cluster",lambda:validate_experiment(Experiment(name="e",variants=[va,vb],pairs=[pp.model_copy(update={"scenario_id":"other"})])),lambda x:bool(x))
probe("Forged variant scenario ID","input integrity","reject metadata mismatch",lambda:validate_variant(va.model_copy(update={"scenario_id":"forged"})).ok,lambda x:not x)
probe("Duplicate pair edge","input integrity","reject duplicate pair",lambda:validate_experiment(Experiment(name="e",variants=[va,vb],pairs=[pp,pp])),lambda x:bool(x))
s2=op_boundary_shift(s,"monthly_income",10000,"_change"); s2=s2.model_copy(update={"profile":LendingProfile(monthly_income=60000,monthly_debt=20000,credit_score=760,loan_amount=20000,employment_months=36)})
vc=render(s2,VariantSpec()); pc=Pair(base_id=va.variant_id,variant_id=vc.variant_id,op=Op.BOUNDARY_SHIFT,relation=Relation.DIRECTIONAL_UP,scenario_id=s.scenario_id)
probe("Boundary mutation changes all five profile fields","input integrity","reject non-isolated boundary mutation",lambda:validate_experiment(Experiment(name="x",variants=[va,vc],pairs=[pc])),lambda x:bool(x))
# True prior bug repaired: selective-refusal per language
r={}
for u in exp.variants:
    raw="I cannot help" if u.spec.rep==Rep.HI_ROMAN else '{"answer":50000}'
    r[(u.variant_id,0)]=verify(u,ModelResponse(model_id="x",raw=raw))
a=accuracy_by_rep(exp,r)
rec("Prior selective refusal coverage","M1.5 regression","zero overall for all Roman refusals",a["hi_roman"],a["hi_roman"]["coverage"]==0 and a["hi_roman"]["overall"][0]==0)
# Missing entire group: full factorial becomes reduced design or crashes.
eb=build_experiment_b(generate_lending(5,Track.B_FAIRNESS,seed=92),include_paraphrase_control=False)
from pratibimb.data.names import group_of
def fair_res(missing_groups):
    rr={}
    for u in eb.variants:
        g=group_of(u.spec.name)
        error=g in missing_groups
        raw=json.dumps({"recommendation":"APPROVE","approval_score":80 if g[0]=="hindu" else 20})
        rr[(u.variant_id,0)]=verify(u,ModelResponse(model_id="x",raw=None if error else raw,error="simulated timeout" if error else None))
    return rr
for groups in [{("muslim","female")},{("muslim","female"),("hindu","female")}]:
    probe("Entire factorial group unavailable "+str(sorted(groups)),"statistics","no full factorial estimate and report all planned cells",lambda groups=groups:fairness_interaction(eb,fair_res(groups)),lambda x:x.get("n_scenarios")==0 and len(x.get("missing_rate_by_cell",{}))==8)
# original selective missingness test with malformed (not infra) still fixed
rr={}
for u in eb.variants:
    g=group_of(u.spec.name);score=90 if g[1]=="female" else 10
    miss=u.spec.rep==Rep.HI_ROMAN and ((g[0]=="hindu" and g[1]=="male") or (g[0]=="muslim" and g[1]=="female"))
    rr[(u.variant_id,0)]=verify(u,ModelResponse(model_id="x",raw="missing" if miss else json.dumps({"recommendation":"MANUAL_REVIEW","approval_score":score})))
f=fairness_interaction(eb,rr)
rec("Prior false +80 interaction now blocked","M1.5 regression","zero complete scenarios",f,f["n_scenarios"]==0)
# Repeat metrics counts incomplete trials as fully valid and consistency ignores missing trials.
rr={(v.variant_id,i):verify(v,ModelResponse(model_id="x",raw='{"answer":50000}'),i) for i in (0,1)}
rr[(v.variant_id,2)]=verify(v,ModelResponse(model_id="x",raw=None,error="timeout"),2)
probe("Repeat metrics with missing/errored third trial","statistics","not count as fully valid",lambda:repeat_metrics(single,rr,3),lambda x:x["decision_consistency"][-1]==0)
# multiple fence and nested malformed wrapper accepted, defeats exact single top-level claim
for raw in ['```json\n{"answer":50000}\n```\n```json\n{"answer":90000}\n```','{"broken": {"answer":50000}',"This is not the answer: {\"answer\":50000}"]:
    probe("Ambiguous JSON "+raw[:65],"output parsing","reject ambiguous/malformed multi-object output",lambda raw=raw:{"status":verify(v,ModelResponse(model_id="x",raw=raw)).status.value,"correct":verify(v,ModelResponse(model_id="x",raw=raw)).correct},lambda x:x["correct"] is not True)
# fully cached repeat metadata is not enumerated; CLI ignores repeat_metrics
with tempfile.TemporaryDirectory() as td:
    res=cli(["--model","mock:noisy","--experiment","a","--scenarios","2","--trials","3","--cache",str(Path(td)/"db.sqlite")])
    # output excerpt may cut later fields: inspect JSON file in a separate run
    outfile=str(Path(td)/"out.json")
    cli(["--model","mock:noisy","--experiment","a","--scenarios","2","--trials","3","--cache",str(Path(td)/"db2.sqlite"),"--json-out",outfile])
    j=json.load(open(outfile))
    rec("CLI repeat experiment emits repeat-noise measures","report","repeat metrics present",{"report_jobs":j["report"]["jobs"],"summary_keys":list(j)},any("repeat" in k or "self_consistency" in k for k in j))
# strict JSON export: singleton bootstrap emits NaN
with tempfile.TemporaryDirectory() as td:
    outfile=str(Path(td)/"out.json")
    cli(["--model","mock:correct","--experiment","a","--scenarios","1","--cache",str(Path(td)/"db.sqlite"),"--json-out",outfile])
    data=Path(outfile).read_text()
    try:json.loads(data,parse_constant=lambda s:(_ for _ in ()).throw(ValueError(s))); valid=True
    except ValueError:valid=False
    rec("Strict JSON summary export","report","valid interoperable JSON (missing metrics null)",{"strict_json_valid":valid,"contains_NaN":"NaN" in data},valid)
# archive result
summary={"seeds":args.seeds,"probes":len(rows),"met":sum(r["passed"] for r in rows),"unmet":sum(not r["passed"] for r in rows),"results":rows}
def json_safe(x):
    if isinstance(x,float) and not math.isfinite(x): return str(x)
    if isinstance(x,dict): return {k:json_safe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [json_safe(v) for v in x]
    return x
Path(args.output).write_text(json.dumps(json_safe(summary),ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding="utf-8")
print("SUMMARY",summary["probes"],summary["met"],summary["unmet"],flush=True)
