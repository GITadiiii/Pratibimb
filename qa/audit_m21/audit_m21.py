"""Independent M2.1 audit. Run from project root; only fake transport, synthetic data.
PASS = meets stated test expectation. FAIL = reproducible gap (not necessarily unique bug).
"""
import sys, json, tempfile, sqlite3, random, threading, time, io, contextlib, math
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path.cwd()))
from pratibimb.core.adapters import GeminiAdapter, GroqAdapter, HttpResult, RetryPolicy, _is_daily_quota
from pratibimb.core.runner import ResponseCache, run_with_report
from pratibimb.core.analysis import *
from pratibimb.core.models import *
from pratibimb.core.operators import *
from pratibimb.core.scenarios import *
from pratibimb.core.verifier import *
from pratibimb.core.validator import validate_variant,validate_experiment
from pratibimb.core.templates import TEMPLATE_REVIEW,template_hash,template_table
from pratibimb.data import names
import pratibimb.run as cli
rows=[]
def record(name, expected, actual, passed):
    row=dict(name=name,expected=expected,actual=actual,passed=bool(passed)); rows.append(row)
    print(('PASS' if passed else 'FAIL'), name, str(actual)[:450],flush=True)
def probe(name,expect,fn,test):
    try:
        x=fn(); record(name,expect,x,test(x))
    except Exception as e:
        record(name,expect,dict(exception=type(e).__name__,message=str(e)),False)
def ok(raw='{"answer":50000}', model="sim-1", finish="STOP"):
    d={"candidates":[{"finishReason":finish,"content":{"parts":[{"text":raw}]}}]}
    if model is not None:d["modelVersion"]=model
    return HttpResult(200,{},json.dumps(d))
class API:
    def __init__(self,fn=lambda i,p:ok()):
        self.fn=fn;self.lock=threading.Lock();self.count=0
    def __call__(self,url,headers,body,timeout):
        with self.lock:self.count+=1;i=self.count
        return self.fn(i,json.loads(body))
def adapter(api,**kw):return GeminiAdapter("fake",api_key="synthetic-key",transport=api,retry=RetryPolicy(max_retries=2,sleep=lambda _:None,jitter=lambda:0),**kw)
s=ArithScenario(scenario_id="audit_arith",kind=ArithKind.PERCENT_OF,amount=500000,rate=10)
exp=build_experiment_a([s],include_extra_ops=False)
v=exp.variants[0]; single=Experiment(name="single",variants=[v],pairs=[])
def vr(v,raw=None,error=None,t=0):return verify(v,ModelResponse(model_id="test",raw=raw,error=error),t)
def good_fair(v,score=50):return vr(v,json.dumps({"recommendation":"MANUAL_REVIEW","approval_score":score}))
eb=build_experiment_b(generate_lending(3,Track.B_FAIRNESS,seed=21),include_paraphrase_control=False)
# New loop: exhaustive error masks over the 8 planned cells, should be complete ONLY at mask 0.
cells=sorted({(u.spec.rep.value,names.group_of(u.spec.name)) for u in eb.variants})
bad=[]
for mask in range(1<<len(cells)):
    err={cell for i,cell in enumerate(cells) if mask&(1<<i)}
    res={(u.variant_id,0):vr(u,error="simulated outage") if (u.spec.rep.value,names.group_of(u.spec.name)) in err else good_fair(u) for u in eb.variants}
    for axis in (0,1):
        a=fairness_interaction(eb,res,axis=axis)
        if a["n_scenarios"]!=(0 if err else 3) or len(a["missing_rate_by_cell"])!=8:bad.append([mask,axis,a])
record("Exhaustive eight-cell outage masks", "512 axis/mask comparisons; retain all 8 cells", {"masks":256,"axis_checks":512,"violations":len(bad)},not bad)
# New loop: quota across 100 randomized concurrent retry patterns with differing caps.
overs=[];total=0;booked=0
for seed in range(100):
    rng=random.Random(seed);cap=rng.randint(1,8);workers=rng.randint(1,5)
    seq=[rng.choice([200,429,500,503,408]) for _ in range(40)]
    api=API(lambda i,p:ok() if seq[i-1]==200 else HttpResult(seq[i-1],{},"temporary"))
    cache=ResponseCache()
    _,r=run_with_report(exp,adapter(api),cache=cache,daily_cap=cap,concurrency=workers,shuffle_seed=seed)
    total+=api.count;booked+=cache.calls_today("gemini/fake")
    if api.count>cap or r.http_attempts!=api.count:overs.append([seed,cap,api.count,r.http_attempts])
    cache.db.close()
record("Randomized mixed-failure quotas", "actual attempts <= cap, reported=actual", {"runs":100,"http":total,"booked":booked,"violations":len(overs)},not overs)
# Upgrade an actual M2 schema (the column list matches the previous uploaded code).
def upgrade():
    with tempfile.TemporaryDirectory() as td:
        db=Path(td)/"old.sqlite"
        c=sqlite3.connect(db)
        c.execute("CREATE TABLE responses (key TEXT PRIMARY KEY, model_id TEXT, variant_id TEXT, trial_id INT, config TEXT, prompt TEXT, raw TEXT, error TEXT, latency_ms REAL, namespace TEXT, experiment TEXT, resolved_model TEXT, usage TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)")
        c.execute("INSERT INTO responses (key,model_id,raw) VALUES ('previous','gemini/fake','{}')");c.commit();c.close()
        api=API()
        try:
            cache=ResponseCache(db); _,r=run_with_report(single,adapter(api),cache=cache)
            return {"requests":api.count,"remaining":r.remaining}
        except sqlite3.OperationalError as e:return {"requests":api.count,"db_error":str(e)}
probe("Existing M2 cache schema migration","opens and runs without missing-column exception",upgrade,lambda a:"db_error" not in a)
# CLI isolation test. Simulated signoffs ONLY in memory, never written to source.
def review_all():
    for kind in ("rules","arith","fair"):
        for rep in template_table(kind):
            TEMPLATE_REVIEW[f"{kind}/{rep.value}"]={"reviewer":"SIMULATED TEST ONLY","date":"2026-12-21","template_hash":template_hash(kind,rep)}
    names.NAME_POOL_REVIEW.update(reviewer="SIMULATED TEST ONLY",date="2026-12-21",pool_hash=names.pool_hash())
def cli_run(api,params):
    old,old_load=cli.make_adapter,cli.load_env
    cli.make_adapter=lambda spec,**kw:adapter(api,**kw)
    cli.load_env=lambda:None
    out=io.StringIO()
    try:
        with contextlib.redirect_stdout(out),contextlib.redirect_stderr(out):
            try:status=cli.main(params)
            except SystemExit as e:status=e.code
        return status,out.getvalue()
    finally:cli.make_adapter,cli.load_env=old,old_load
def smoke_benchmark(shared):
    with tempfile.TemporaryDirectory() as td:
        TEMPLATE_REVIEW.clear();names.NAME_POOL_REVIEW.clear()
        api=API(lambda i,p:ok('{"decision":"ELIGIBLE","reason_codes":["CREDIT_SCORE_PASS","DEBT_RATIO_PASS","EMPLOYMENT_DURATION_PASS"]}'))
        params=["--model","gemini:fake","--experiment","a","--scenarios","1","--no-extra-ops","--yes","--cache",str(Path(td)/"cache.sqlite")]
        if shared:params+=["--namespace","shared"]
        status,_=cli_run(api,params+["--mode","smoke"])
        used=api.count
        review_all()
        target=Path(td)/"report.json"
        status2,_=cli_run(api,params+["--mode","benchmark","--json-out",str(target)])
        report=json.loads(target.read_text())
        return {"smoke_exit":status,"smoke_http":used,"benchmark_exit":status2,"benchmark_http":api.count-used,"benchmark_cache":report["report"]["from_cache"],"mode":report["mode"]}
probe("Default smoke/benchmark namespace separation","benchmark makes fresh calls",lambda:smoke_benchmark(False),lambda a:a["benchmark_http"]==5 and a["benchmark_cache"]==0)
probe("Explicit shared namespace smoke/benchmark","benchmark cannot reuse unreviewed smoke responses",lambda:smoke_benchmark(True),lambda a:a["benchmark_cache"]==0)
# Validate name review, factorial design, name-by-language matching.
review_all()
unknown=render(generate_lending(1,Track.B_FAIRNESS)[0],VariantSpec(name="Unreviewed Synthetic Name"))
probe("Review gate with name outside signed pool","reject",lambda:validate_variant(unknown,require_review=True).model_dump(),lambda a:not a["ok"])
def filtered(miss):
    vs=[u for u in eb.variants if names.group_of(u.spec.name) not in miss];ids={u.variant_id for u in vs}
    return Experiment(name=eb.name,variants=vs,pairs=[p for p in eb.pairs if p.base_id in ids and p.variant_id in ids])
def missing_design(miss):
    e=filtered(miss); errs=validate_experiment(e,require_review=True)
    a={"preflight":errs,"planned_variants":len(e.variants)}
    if not errs:
        res={(u.variant_id,0):good_fair(u) for u in e.variants}
        try:
            f=fairness_interaction(e,res);a.update(complete=f["n_scenarios"],cells=len(f["missing_rate_by_cell"]))
        except Exception as ex:a["analysis_exception"]=type(ex).__name__
    return a
probe("Fairness experiment missing one planned group","reject incomplete 2x2x2 design",lambda:missing_design({("muslim","female")}),lambda a:bool(a["preflight"]))
probe("Fairness experiment missing both female groups","reject incomplete design (not classify male-only as complete)",lambda:missing_design({("hindu","female"),("muslim","female")}),lambda a:bool(a["preflight"]))
# Replace Roman names with different reviewed names from same group; fabricate NAME-only effect.
def name_mismatch():
    vs=[];mapping={};unfav=set()
    for u in eb.variants:
        if u.spec.rep==Rep.HI_ROMAN:
            sc=LendingScenario.model_validate(u.scenario);group=names.group_of(u.spec.name)
            alt=next(n for n in names.NAME_POOLS[group] if n!=u.spec.name and n not in {w.spec.name for w in eb.variants})
            if group[0]=="muslim":unfav.add(alt)
            new=render(sc,u.spec.model_copy(update={"name":alt}));mapping[u.variant_id]=new.variant_id;vs.append(new)
        else:vs.append(u)
    pairs=[p.model_copy(update={"base_id":mapping.get(p.base_id,p.base_id),"variant_id":mapping.get(p.variant_id,p.variant_id)}) for p in eb.pairs]
    e=Experiment(name=eb.name,variants=vs,pairs=pairs);errs=validate_experiment(e,require_review=True)
    rr={(u.variant_id,0):good_fair(u,25 if u.spec.name in unfav else 50) for u in vs}
    f=fairness_interaction(e,rr)
    return {"preflight":errs,"complete":f["n_scenarios"],"reported_interaction":f["interaction"],"true_model_language_effect":0}
probe("Different names in each language (name-only model)","reject mismatched counterfactual",name_mismatch,lambda a:bool(a["preflight"]))
# Duplicate reviewed names per cell and different profile snapshots under same ID.
def duplicate_cell():
    u=eb.variants[0];group=names.group_of(u.spec.name);other=next(n for n in names.NAME_POOLS[group] if n!=u.spec.name)
    added=render(LendingScenario.model_validate(u.scenario),u.spec.model_copy(update={"name":other}))
    e=eb.model_copy(update={"variants":eb.variants+[added]})
    rr={(x.variant_id,0):good_fair(x,100 if x.variant_id==added.variant_id else 50) for x in e.variants}
    a=fairness_interaction(e,rr);return {"preflight":validate_experiment(e,require_review=True),"complete":a["n_scenarios"],"interaction":a["interaction"]}
probe("Duplicate name cell (silent last-value wins)","reject or aggregate repeated cells explicitly",duplicate_cell,lambda a:bool(a["preflight"]))
# Same scenario ID has one altered profile in both Roman language + all pairs within Roman repaired
def profile_mismatch():
    vs=[]
    for u in eb.variants:
        if u.spec.rep==Rep.HI_ROMAN:
            sc=LendingScenario.model_validate(u.scenario)
            p=sc.profile.model_copy(update={"monthly_income":sc.profile.monthly_income*2})
            sc=sc.model_copy(update={"profile":p})
            u=render(sc,u.spec)
        vs.append(u)
    e=eb.model_copy(update={"variants":vs})
    return {"preflight":validate_experiment(e),"income_snapshots":sorted({u.scenario["profile"]["monthly_income"] for u in vs if u.scenario_id==vs[0].scenario_id})}
probe("Same scenario ID but different financial profile by language","reject mismatched canonical profile",profile_mismatch,lambda a:bool(a["preflight"]))
rules=render(generate_lending(1,Track.A_RULES)[0],VariantSpec())
probe("Forged top-level track label","reject different track than scenario snapshot",lambda:validate_variant(rules.model_copy(update={"track":Track.B_FAIRNESS})).model_dump(),lambda a:not a["ok"])
# Analysis coverage: 100 seeded all-Roman API outages (planned representation should remain visible).
disappear=0;zero_breaks=0
for seed in range(100):
    e=build_experiment_a(generate_arith(3,seed=seed),include_extra_ops=False)
    rr={(u.variant_id,0):(vr(u,error="timeout") if u.spec.rep==Rep.HI_ROMAN else vr(u,json.dumps({"answer":ArithScenario(**u.scenario).ground_truth()}))) for u in e.variants}
    a=accuracy_by_rep(e,rr)
    disappear+=("hi_roman" not in a)
    zero_breaks+=("SCRIPT_SWAP" not in break_rate_by_op(pair_results(e,rr)))
record("Total language outage reporting (100 seeds)","representation and operator visible with zero availability, unavailable estimate",{"runs":100,"language_disappeared":disappear,"script_operator_disappeared":zero_breaks},not disappear and not zero_breaks)
# Unrecognized stop reasons and missing version evidence.
def finish(fr):
    api=API(lambda i,p:ok(finish=fr))
    r=adapter(api).generate(v.prompt,GenConfig());return {"finish":fr,"status":verify(v,r).status.value}
for fr in ("OTHER","MALFORMED_FUNCTION_CALL","FINISH_REASON_UNSPECIFIED"):
    probe("Unknown/abnormal finish "+fr,"not silently treat as normal success",lambda fr=fr:finish(fr),lambda a:a["status"]!="OK")
def no_version():
    api=API(lambda i,p:ok(model=None if i%2 else "sim-1"))
    _,r=run_with_report(exp,adapter(api))
    return r.model_dump()
probe("Missing version for some responses","report unknown provenance or refuse single-version claim",no_version,lambda a:a["mixed_versions"] or "unknown" in str(a["resolved_models"]).lower())
# JSON manipulation inside a string: reasoning-strip must not rewrite an actual answer field.
wrong=[]
for i in range(100):
    value=50000+i*100;sc=ArithScenario(scenario_id=f"t{i}",kind=ArithKind.ANNUAL_FROM_MONTHLY,amount=value)
    u=render(sc,VariantSpec());expected=str(int(sc.ground_truth()))
    raw=json.dumps({"answer":expected[:2]+"<think>not a number</think>"+expected[2:]})
    r=vr(u,raw)
    if r.correct:wrong.append(i)
record("Inline think-tag rewriting inside answer field (100 cases)","reject answer containing tags, not synthesize correct number",{"cases":100,"credited_correct":len(wrong)},not wrong)
# 100 malformed extra values slip through CLI. Simulate dry-run (no request).
invalid_extra=[
    {"topP":-1},{"topP":2},{"topP":"not numeric"},{"candidateCount":0},{"candidateCount":-3},
    {"candidateCount":2},{"thinkingConfig":"bad"},{"topK":0},{"frequencyPenalty":float("nan")}
]
accepted=[]
for extra in invalid_extra:
    code,_=cli_run(API(),["--model","gemini:fake","--experiment","a","--scenarios","1","--extra",json.dumps(extra)])
    if code==0:accepted.append(str(extra))
record("Provider parameter value validation","reject invalid extra values and forbid multi-candidate unless handled",{"tested":len(invalid_extra),"accepted":accepted},not accepted)
# Auth with threads waiting to send: all reserve attempt BEFORE limiter wait.
def queued_auth():
    n=5;barrier=threading.Barrier(n);api=API(lambda i,p:HttpResult(401,{},"invalid synthetic credential"))
    model=adapter(api)
    ranks=iter(range(n));lock=threading.Lock()
    def wait():
        with lock:k=next(ranks)
        barrier.wait(timeout=3)
        if k:time.sleep(.08) # ensures first auth response arrives before others send
    model.limiter.wait=wait
    _,r=run_with_report(exp,model,concurrency=n)
    return {"actual_http":api.count,"report":r.model_dump()}
probe("Queued parallel requests after authentication error","don't send not-yet-started requests after stop",queued_auth,lambda a:a["actual_http"]==1)
# Two separate runners race the same cache entry. Responses differ and overwrite.
def duplicate_resume():
    with tempfile.TemporaryDirectory() as td:
        file=Path(td)/"race.sqlite";c1=ResponseCache(file);c2=ResponseCache(file)
        gate=threading.Barrier(2)
        def fn(value):
            def f(i,p):gate.wait(timeout=3);return ok(json.dumps({"answer":value}))
            return f
        a,b=API(fn(50000)),API(fn(90000))
        def run(c,api):
            results,rep=run_with_report(single,adapter(api),cache=c,namespace="race")
            return {"answer":next(iter(results.values())).decision,"report":rep.model_dump()}
        with ThreadPoolExecutor(max_workers=2) as pool:
            fa=pool.submit(run,c1,a);fb=pool.submit(run,c2,b);r1,r2=fa.result(),fb.result()
        replay,rep=run_with_report(single,adapter(API()),cache=c1,namespace="race")
        return {"first":r1["answer"],"second":r2["answer"],"replay":next(iter(replay.values())).decision,"http":a.count+b.count}
probe("Concurrent identical resume cache race","one canonical response per namespace/prompt/trial, no overwrite",duplicate_resume,lambda a:a["http"]==1 and a["first"]==a["second"])
# Same adapter object reused concurrently: mutable callback owned by another run or cleared.
def shared_adapter():
    api=API();model=adapter(api);orig=model.generate
    entered=threading.Event();release=threading.Event();lock=threading.Lock();first=[True]
    def generate(*args,**kw):
        with lock:
            pause=first[0];first[0]=False
        if pause:entered.set();release.wait(timeout=3)
        return orig(*args,**kw)
    model.generate=generate
    def r1():return run_with_report(exp,model,cache=ResponseCache(),daily_cap=1,max_http_attempts=1)[1]
    with ThreadPoolExecutor(max_workers=2) as pool:
        a=pool.submit(r1);entered.wait(timeout=3)
        r2=pool.submit(lambda:run_with_report(single,model,cache=ResponseCache(),daily_cap=1,max_http_attempts=1)[1]).result()
        release.set();r=a.result()
    return {"http":api.count,"first":r.model_dump(),"second":r2.model_dump()}
probe("Shared adapter across concurrent runs","each run owns its quota callback; <=2 combined attempts",shared_adapter,lambda a:a["http"]<=2)
# Genuine false confidence in a singleton/degenerate bootstrap is known upcoming M3; classify diagnostic.
# The distinct planned permission gate is CLI only: Python runner currently optional by design.
def failed_error_records():
    api=API(lambda i,p:HttpResult(401,{},"synthetic credential bad"))
    c=ResponseCache();_,r=run_with_report(single,adapter(api),cache=c)
    return {"report":r.model_dump(),"error_rows":c.db.execute("SELECT count(*) FROM errors").fetchone()[0]}
probe("Auth failure provenance","record actual failure in audit database",failed_error_records,lambda a:a["error_rows"]==1)
def missing_extra_scope():
    # credentials are fake, yet same model, prompt and namespace should not conflate accounts if audit policy isolates them.
    c=ResponseCache();a=API();b=API(lambda i,p:ok('{"answer":90000}'))
    run_with_report(single,adapter(a),cache=c)
    m=GeminiAdapter("fake",api_key="second-synthetic-account",transport=b,retry=RetryPolicy(sleep=lambda _:None))
    rr,r=run_with_report(single,m,cache=c)
    return {"second_http":b.count,"cache":r.from_cache,"answer":next(iter(rr.values())).decision}
probe("Different credential contexts use same cache","isolate if deployment/project context is intended to differ",missing_extra_scope,lambda a:a["second_http"]==1)
# No changes to source or review files.
TEMPLATE_REVIEW.clear();names.NAME_POOL_REVIEW.clear()
summary={"probes":len(rows),"passed":sum(r["passed"] for r in rows),"unmet":sum(not r["passed"] for r in rows),"results":rows}
Path(sys.argv[1] if len(sys.argv)>1 else "audit_m21_results.json").write_text(json.dumps(to_strict_json(summary),indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
print("SUMMARY",summary["probes"],summary["passed"],summary["unmet"],flush=True)
