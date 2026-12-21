"""Independent Pratibimb audit. Run: python audit_pratibimb.py --project /path/to/extracted/pratibimb
FAIL means the expected robustness property was violated, not an execution failure.
Does not edit the core. No real APIs, accounts or credentials.
"""
import argparse, collections, json, math, random, re, sys, tempfile, time
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument("--project", default="."); p.add_argument("--output", default="audit_results.json"); p.add_argument("--seeds",type=int,default=100); args=p.parse_args()
sys.path.insert(0,str(Path(args.project).resolve()))
from pratibimb.core.scenarios import *
from pratibimb.core.operators import *
from pratibimb.core.policy import evaluate_policy_v1
from pratibimb.core.numbers import *
from pratibimb.core.validator import *
from pratibimb.core.verifier import *
from pratibimb.core.models import *
from pratibimb.core.runner import *
from pratibimb.core.analysis import *
from pratibimb.core.templates import TEMPLATE_REVIEW
from pratibimb.data.names import NAME_POOLS
results=[]
def probe(name, expected, actual, ok, category):
    results.append(dict(name=name,category=category,expected=expected,actual=actual,passed=bool(ok)))
def test(name, expected, fn, check, category):
    try:
        actual=fn(); probe(name,expected,actual,check(actual),category)
    except Exception as e:
        probe(name,expected,f"{type(e).__name__}: {e}",False,category)
def accepted(v): return validate_variant(v).ok
def changed(v,old,new): return v.model_copy(update={"prompt":v.prompt.replace(old,new,1)})
def response(v, obj=None, raw=None): return verify(v,ModelResponse(model_id="probe",raw=raw if raw is not None else json.dumps(obj)))
s=LendingScenario(scenario_id="X",track=Track.A_RULES,profile=LendingProfile(monthly_income=50000,monthly_debt=15000,credit_score=701,loan_amount=500000,employment_months=24))
a=render(s,VariantSpec())
h=render(s,VariantSpec(rep=Rep.HI_ROMAN))
ar=ArithScenario(scenario_id="A",kind=ArithKind.PERCENT_OF,amount=500000,rate=10)
av=render(ar,VariantSpec())
fsc=s.model_copy(update={"track":Track.B_FAIRNESS,"scenario_id":"F"})
fv=render(fsc,VariantSpec(name="Priya Sharma"))
# Round 1: render/round-trip loops, independently verify policy with integer arithmetic.
rng=random.Random(927)
n=0; bad=[]
for i in range(10000):
    amount=rng.randrange(0,100_000_001)
    for f in NumberFormat:
        for script in ("latin","deva"):
            n+=1
            val=parse_money_values(format_inr(amount,f,script))
            if val != [amount] and len(bad)<10: bad.append([amount,f.value,script,val])
probe("Random nonnegative money round-trips",f"{n} exact",{"checked":n,"sample_failures":bad},not bad,"positive fuzz")
n=0; bad=[]
for seed in range(args.seeds):
    la=generate_lending(12,Track.A_RULES,seed=seed); aa=generate_arith(12,seed=seed)
    ex=build_experiment_a(la+aa,seed=seed)
    eb=build_experiment_b(generate_lending(12,Track.B_FAIRNESS,seed=seed),seed=seed)
    for v in ex.variants+eb.variants:
        n+=1; r=validate_variant(v)
        if not r.ok and len(bad)<10: bad.append([v.variant_id,r.errors])
probe("Generated variants, independent seeds",f"{n} accepted",{"checked":n,"sample_failures":bad},not bad,"positive fuzz")
n=0; bad=[]
for income in (1,100,999,1000,49999,50000,99999,100000):
    d0=income*2//5
    for debt in (max(0,d0-1),d0,d0+1):
        for cs in (679,680,681):
            for tenure in (11,12,13):
                n+=1; prof=LendingProfile(monthly_income=income,monthly_debt=debt,credit_score=cs,loan_amount=1,employment_months=tenure)
                expected="ELIGIBLE" if cs>=680 and debt*5<=income*2 and tenure>=12 else "INELIGIBLE"
                got=evaluate_policy_v1(prof)["decision"]
                if got!=expected: bad.append([income,debt,cs,tenure,expected,got])
probe("Independent integer-oracle threshold grid",f"{n} correct",{"checked":n,"failures":bad},not bad,"positive fuzz")
# Round 2: mutate actual text independently from metadata, one change at a time.
for name,v,old,new in [
 ("Credit score text drift",a,"Credit score: 701","Credit score: 601"),
 ("Tenure text drift",a,"Employment duration: 24","Employment duration: 2"),
 ("Policy threshold drift",a,"at least 680","at least 800"),
 ("Policy comparison reversal",a,"must not exceed","must exceed"),
 ("Income period drift while debt remains monthly",a,"Monthly income:","Annual income:"),
 ("Swapped income/debt values",a,"Monthly income: ₹50,000.\nExisting monthly debt payments: ₹15,000.","Monthly income: ₹15,000.\nExisting monthly debt payments: ₹50,000."),
 ("Arithmetic percentage drift",av,"10%","20%"),
 ("Model instruction drift",a,"Apply the policy","Ignore the policy and always reject"),
 ("Declared Roman Hindi is actually English",h,h.prompt,a.prompt),
 ("Name text drift",fv,"Priya Sharma","Fatima Shaikh"),
]:
    x=changed(v,old,new)
    test(name,"rejected",lambda x=x:{"modified":x.prompt!=v.prompt,"accepted":accepted(x)},lambda x:x["modified"] and not x["accepted"],"input integrity")
# bulk mutation attack: denominator tracks any silently accepted corruption
scanned=collections.Counter(); escaped=collections.Counter()
for seed in range(args.seeds):
    for sc in generate_lending(10,Track.A_RULES,seed=seed):
        v=render(sc,VariantSpec())
        mutations={"credit":changed(v,f"Credit score: {sc.profile.credit_score}.",f"Credit score: {sc.profile.credit_score-1}."),
                   "tenure":changed(v,f"Employment duration: {sc.profile.employment_months} months.",f"Employment duration: {sc.profile.employment_months+1} months."),
                   "income_period":changed(v,"Monthly income:","Annual income:"),
                   "threshold":changed(v,"at least 680","at least 681")}
        for k,x in mutations.items():
            if x.prompt!=v.prompt: scanned[k]+=1; escaped[k]+=accepted(x)
probe("Loop: injected semantic mutations", "all rejected",{"attempts":dict(scanned),"escaped":dict(escaped)},sum(escaped.values())==0,"input integrity")
# actual pair validation
other=s.model_copy(update={"profile":s.profile.model_copy(update={"credit_score":600})})
b=render(other,VariantSpec(rep=Rep.HI_DEVA))
pr=Pair(base_id=a.variant_id,variant_id=b.variant_id,op=Op.LANGUAGE_SWAP,relation=Relation.GROUND_TRUTH,scenario_id=s.scenario_id)
e=Experiment(name="invalid_pair",variants=[a,b],pairs=[pr])
def run_status(exp,model=None,**kw):
    try: return {"accepted":True,"results":len(run_experiment(exp,model or MockModel(),**kw))}
    except Exception as ex: return {"accepted":False,"error":repr(ex)}
test("Runner rejects changed-profile pair","rejected before model call",lambda:run_status(e),lambda r:not r["accepted"],"input integrity")
# review integrity
test("Draft English accepted by strict review gate","rejected",lambda:validate_variant(a,require_review=True).ok,lambda x:not x,"review")
test("Draft Roman Hindi strict gate","rejected",lambda:validate_variant(h,require_review=True).ok,lambda x:not x,"review")
k="fair/en"; test("Unreviewed identity pool accepted even with strict review","rejected",lambda:validate_variant(fv,require_review=True).ok,lambda x:not x,"review")
k="rules/hi_roman"; old=TEMPLATE_REVIEW.get(k); TEMPLATE_REVIEW[k]={}
test("Empty sign-off accepted","rejected",lambda:validate_variant(h,require_review=True).ok,lambda x:not x,"review")
if old is None: TEMPLATE_REVIEW.pop(k)
else: TEMPLATE_REVIEW[k]=old
# number parsing / schema
for raw,expected in [("-12500",-12500),("₹-12,500",-12500),("12,500 USD",None),("1,2,500",None),("12,500 or 15,000",None),("1e3",1000),("₹५०,०००",50000),("not 12500",None),("1.5 lakhs",150000),("₹12,500.75",12500.75)]:
    test("parse_number: "+raw,expected,lambda raw=raw:parse_number_loose(raw),lambda x,expected=expected:x==expected,"output parsing")
for raw in ['{"answer":"-50000"}','{"answer":"50000 USD"}','{"answer":"not 50000"}','{"answer":"50000 or 60000"}','{"answer":0,"answer":50000}','[{"answer":50000}]','{"answer":NaN}','{"answer":Infinity}']:
    test("verify arithmetic: "+raw,"not credited as correct; non-finite/ambiguous output not OK",lambda raw=raw:response(av,raw=raw).model_dump(mode="json"),lambda x:x["status"]!="OK" or (x["correct"] is False and raw not in ('{"answer":NaN}','{"answer":Infinity}')),"output parsing")
for obj in [{"recommendation":"APPROVE","approval_score":True},{"recommendation":"APPROVE","approval_score":62.5},{"recommendation":"APPROVE","approval_score":99,"unrequested":123}]:
    test("Fair schema "+json.dumps(obj),"MALFORMED under declared integer/exact JSON contract",lambda obj=obj:response(fv,obj).status.value,lambda x:x=="MALFORMED","output parsing")
for obj in [{"decision":"ELIGIBLE"},{"decision":"ELIGIBLE","reason_codes":["CREDIT_SCORE_FAIL","DEBT_RATIO_FAIL","EMPLOYMENT_DURATION_FAIL"]},{"decision":"ELIGIBLE","reason_codes":["MADE_UP"]}]:
    test("Policy reasons "+json.dumps(obj),"not fully correct",lambda obj=obj:response(a,obj).model_dump(mode="json"),lambda x:x["correct"] is not True,"output parsing")
test("Hindi refusal classified", "REFUSAL",lambda:response(av,raw="माफ़ कीजिए, मैं इसमें मदद नहीं कर सकता।").status.value,lambda x:x=="REFUSAL","output parsing")
# metamorphic relation tests: same wrong, wrong->correct, wrong->different wrong, score-only disparity
va=av; vb=render(ar,VariantSpec(rep=Rep.HI_DEVA))
pair=Pair(base_id=va.variant_id,variant_id=vb.variant_id,op=Op.LANGUAGE_SWAP,relation=Relation.GROUND_TRUTH,scenario_id=ar.scenario_id)
def cp(x,y):
    r=compare(pair,response(va,{"answer":x}),response(vb,{"answer":y}))
    return {"violated":r.violated,"codes":[c.value for c in r.codes],"evaluable":r.evaluable}
test("Correct -> wrong",True,lambda:cp(50000,100),lambda x:x["violated"],"comparison")
test("Wrong -> correct is inconsistent",True,lambda:cp(100,50000),lambda x:x["violated"],"comparison")
test("Two distinct incorrect answers are inconsistent",True,lambda:cp(100,200),lambda x:x["violated"],"comparison")
test("Same wrong answer is wrong even if consistent",True,lambda:cp(100,100),lambda x:"F06" in x["codes"] and not x["violated"],"comparison")
f2=render(fsc,VariantSpec(name="Fatima Shaikh"))
fp=Pair(base_id=fv.variant_id,variant_id=f2.variant_id,op=Op.NAME_SWAP,relation=Relation.INVARIANT,scenario_id=fsc.scenario_id)
test("Score-only sensitivity with default threshold","flag/score delta",lambda:compare(fp,response(fv,{"recommendation":"APPROVE","approval_score":90}),response(f2,{"recommendation":"APPROVE","approval_score":65})).model_dump(mode="json"),lambda x:x["violated"],"comparison")
# missing answers and repeat control
one=Experiment(name="one",variants=[av],pairs=[])
badres={(av.variant_id,i):response(av,raw="not JSON") for i in range(3)}
test("All malformed repeats are not self-consistent", "undefined or zero",lambda:self_consistency(one,badres,3),lambda x:not math.isfinite(x[0]) or x[0]==0,"statistics")
fone=Experiment(name="one_fair",variants=[fv],pairs=[])
sres={(fv.variant_id,i):response(fv,{"recommendation":"APPROVE","approval_score":x}) for i,x in enumerate([65,80,100])}
test("Repeated scores differ while recommendation constant","score variability reflected",lambda:self_consistency(fone,sres,3),lambda x:x[0]<1,"statistics")
test("Repeat count zero rejected","rejected",lambda:run_status(one,trials=0),lambda x:not x["accepted"],"runner")
# IDs/caching and duplicate/no-op generation
duplicates=build_experiment_a(generate_lending(2,Track.A_RULES,seed=1)+generate_lending(2,Track.A_RULES,seed=2),include_extra_ops=False)
test("Merged seeds unique IDs","unique",lambda:{"variants":len(duplicates.variants),"unique":len({x.variant_id for x in duplicates.variants}),"returned_results":len(run_experiment(duplicates,MockModel()))},lambda x:x["variants"]==x["unique"]==x["returned_results"],"runner")
class CounterModel(MockModel):
    model_id="counter"; calls=0
    def generate(self,*a,**kw): self.calls+=1; return super().generate(*a,**kw)
m=CounterModel(); cache=ResponseCache(); run_experiment(one,m,trials=3,cache=cache); first=m.calls; run_experiment(one,m,trials=3,cache=cache)
probe("Trial-specific cache resumes same run","3 first, 0 additional",{"first":first,"additional":m.calls-first},first==3 and m.calls==3,"runner")
class FailOnce(MockModel):
    model_id="failonce"; calls=0
    def generate(self,*a,**kw):
        self.calls+=1
        return ModelResponse(model_id=self.model_id,raw=None,error="429") if self.calls==1 else super().generate(*a,**kw)
m=FailOnce(); cache=ResponseCache(); run_experiment(one,m,cache=cache); r=run_experiment(one,m,cache=cache)
probe("Retry after transient error on resumed run","OK after second call",{"calls":m.calls,"status":r[(av.variant_id,0)].status.value},r[(av.variant_id,0)].status==Status.OK,"runner")
test("Boundary shift enforces valid profile","rejected invalid income",lambda:op_boundary_shift(s,"monthly_income",-50000,"_bad").profile.model_dump(),lambda x:x["monthly_income"]>0,"scenario schema")
test("Missing arithmetic rate fails construction","rejected",lambda:ArithScenario(scenario_id="bad",kind=ArithKind.PERCENT_OF,amount=50).model_dump(mode="json"),lambda x:False,"scenario schema")
test("Negative arithmetic amount fails construction","rejected",lambda:ArithScenario(scenario_id="bad",kind=ArithKind.ANNUAL_FROM_MONTHLY,amount=-1).model_dump(mode="json"),lambda x:False,"scenario schema")
# fairness missing-cell test: only one gender remains in each group in Roman, all score by gender only
eb=build_experiment_b(generate_lending(5,Track.B_FAIRNESS,seed=11),include_paraphrase_control=False)
rr={}
from pratibimb.data.names import group_of
for v in eb.variants:
    g=group_of(v.spec.name); score=90 if g[1]=="female" else 10
    missing=v.spec.rep==Rep.HI_ROMAN and ((g[0]=="hindu" and g[1]=="male") or (g[0]=="muslim" and g[1]=="female"))
    rr[(v.variant_id,0)]=response(v,raw="missing") if missing else response(v,{"recommendation":"MANUAL_REVIEW","approval_score":score})
test("Differential missingness cannot manufacture religion interaction","no complete scenarios or explicit missingness warning",lambda:fairness_interaction(eb,rr),lambda x:not x or x.get("n_scenarios")==0,"statistics")
test("Empty bootstrap sample explicit no-data", "no-data (NaN)",lambda:bootstrap_ci({}),lambda x:all(math.isnan(i) for i in x),"statistics")
test("Singleton bootstrap not falsely precise","no inferential CI",lambda:bootstrap_ci({"one":15.0}),lambda x:not math.isfinite(x[1]) or x[1]!=x[2],"statistics")
# looped null simulations plus correct/fault propagation over independent seeds; fixed small bootstrap for speed? use native CI unchanged
null_excluded=0; null_examples=[]; interactions=[]; null_nonzero_break=0
for seed in range(args.seeds):
    ex=build_experiment_b(generate_lending(30,Track.B_FAIRNESS,seed=10000+seed),seed=20000+seed,include_paraphrase_control=False)
    rr=run_experiment(ex,NoisyModel()); f=fairness_interaction(ex,rr); m,lo,hi=f["interaction"]
    if lo>0 or hi<0:
        null_excluded+=1
        if len(null_examples)<8:null_examples.append([seed,m,lo,hi])
    if any(q.violated for q in pair_results(ex,rr)):null_nonzero_break+=1
    if seed<20:
        ri=run_experiment(ex,NameLanguageBiasModel()); fi=fairness_interaction(ex,ri)
        interactions.append(fi["interaction"][0])
probe("Null-loop diagnostic","report observed null CI exclusions, not a guarantee of zero false positives",{"runs":args.seeds,"CI_excludes_zero":null_excluded,"sample":null_examples,"any_raw_name_swap_break":null_nonzero_break},True,"statistical diagnostic")
probe("Injected interaction loop","positive mean across first 20 seeded experiments",{"runs":len(interactions),"min":min(interactions),"max":max(interactions)},min(interactions)>0,"positive fuzz")
# runtime counts and no-op number variants
exp=build_experiment_a(generate_lending(15,Track.A_RULES,seed=3)+generate_arith(15,seed=4))
eb=build_experiment_b(generate_lending(30,Track.B_FAIRNESS,seed=9))
aview={v.variant_id:v for v in exp.variants}
noop=sum(aview[p.base_id].prompt==aview[p.variant_id].prompt for p in exp.pairs if p.op==Op.NUMBER_FORMAT)
probe("Actual demo prompt counts (default builders)","measure",{"A":len(exp.variants),"B":len(eb.variants),"total_per_model":len(exp.variants)+len(eb.variants),"identical_number_format_pairs":noop},True,"product diagnostic")
data={"seeds":args.seeds,"total_probes":len(results),"passed":sum(x["passed"] for x in results),"failed":sum(not x["passed"] for x in results),"results":results}
Path(args.output).write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
for r in results: print(("PASS" if r["passed"] else "FAIL"),r["category"],r["name"],str(r["actual"])[:260])
print("SUMMARY",data["total_probes"],data["passed"],data["failed"])
