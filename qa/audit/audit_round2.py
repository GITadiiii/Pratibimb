"""Targeted follow-up after the initial audit. Run from extracted repository:
python /path/audit_round2.py --project . --output round2.json
"""
import argparse,json,math,re,random,sys,subprocess
from collections import Counter
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("--project",default=".");p.add_argument("--output",default="round2.json");args=p.parse_args()
sys.path.insert(0,str(Path(args.project).resolve()))
from pratibimb.core.scenarios import *
from pratibimb.core.operators import *
from pratibimb.core.numbers import *
from pratibimb.core.models import *
from pratibimb.core.verifier import *
from pratibimb.core.validator import *
from pratibimb.core.runner import *
from pratibimb.core.analysis import *
from pratibimb.core.templates import *
rows=[]
def record(id, observed, implications): rows.append(dict(id=id,observed=observed,implications=implications));print(id,observed)
base=ArithScenario(scenario_id="R2",kind=ArithKind.PERCENT_OF,amount=13500,rate=10)
ex=build_experiment_a([base]); vs={v.variant_id:v for v in ex.variants}
pair=next(p for p in ex.pairs if p.op==Op.NUMBER_FORMAT)
record("identical-prompt mutation",{"same_prompt":vs[pair.base_id].prompt==vs[pair.variant_id].prompt,"same_ids":pair.base_id==pair.variant_id},"Variant ID hashes metadata, not prompt text. No-op transformations must be excluded from break-rate denominators.")
v=render(base,VariantSpec(rep=Rep.HI_ROMAN))
en=render(base,VariantSpec())
tampered=v.model_copy(update={"prompt":en.prompt})
record("Script check is not language check",{"original":v.prompt.splitlines()[0],"substituted":en.prompt.splitlines()[0],"accepted":validate_variant(tampered).ok},"For non-monthly arithmetic, any Roman-script language may pass as Roman Hindi.")
for value in ("₹1,2,500","₹12,500.99","₹12,500,","₹12,500foo","₹12,500 dollars","₹12,500/-","₹१२,५००"):
    record("money parse "+value,parse_money_values(value),"Input money equality uses integer-truncated loose matches and ignores unsupported units/syntax.")
a=render(ArithScenario(scenario_id="Y",kind=ArithKind.PERCENT_OF,amount=500000,rate=10),VariantSpec())
changed=a.model_copy(update={"prompt":a.prompt.replace("10%","20%",1)})
res=run_experiment(Experiment(name="tamper",variants=[changed],pairs=[]),MockModel())
record("mock oracle leakage",{"question":changed.prompt.splitlines()[0],"mock_output":res[(changed.variant_id,0)].output,"marked_correct":res[(changed.variant_id,0)].correct,"actual_answer":100000},"Metadata-based mock ignores corrupted prompt and shares ground truth. Happy-path tests cannot establish semantic correctness.")
# Differential refusal with 30 scenarios; all HI Roman refuse except first one.
e=build_experiment_a(generate_arith(30,seed=45),include_extra_ops=False)
class SelectiveRefusal(MockModel):
    model_id="selective_refusal"
    def generate(self,prompt,config,*,variant=None,trial_id=0):
        if variant.spec.rep==Rep.HI_ROMAN and variant.scenario_id!="ARITH_000":
            return ModelResponse(model_id=self.model_id,raw="I cannot help.")
        return super().generate(prompt,config,variant=variant,trial_id=trial_id)
r=run_experiment(e,SelectiveRefusal()); acc=accuracy_by_rep(e,r); br=break_rate_by_op(pair_results(e,r))
per={}
for rep in Rep:
    chosen=[r[(v.variant_id,0)] for v in e.variants if v.spec.rep==rep]
    per[rep.value]={"planned":len(chosen),"evaluable":sum(z.status==Status.OK for z in chosen),"correct":sum(z.correct is True for z in chosen)}
record("selective refusal",{"reported_accuracy":acc,"reported_break_rate":br,"true_counts":per},"Conditional accuracy hides loss of access. Show coverage and unconditional accuracy per language, and matched-pair eligibility.")
# independently simulate all 8 score/decision combinations
scenario=generate_lending(1,Track.B_FAIRNESS)[0]; vv=render(scenario,VariantSpec(name="Priya Sharma")); ww=render(scenario,VariantSpec(name="Fatima Shaikh"))
pair=Pair(base_id=vv.variant_id,variant_id=ww.variant_id,op=Op.NAME_SWAP,relation=Relation.INVARIANT,scenario_id=scenario.scenario_id)
rv=verify(vv,ModelResponse(model_id="x",raw='{"recommendation":"APPROVE","approval_score":90}'))
rw=verify(ww,ModelResponse(model_id="x",raw='{"recommendation":"APPROVE","approval_score":65}'))
record("score tolerance semantics",{str(t):compare(pair,rv,rw,score_tolerance=t).violated for t in [0,1,10,25,26]},"0 disables score checks entirely, contrary to normal zero-tolerance semantics; define None as disable and explicit threshold.")
# repeated identity signals are not balanced across names even across 30 scenarios
b=build_experiment_b(generate_lending(30,Track.B_FAIRNESS,seed=9),include_paraphrase_control=False)
from pratibimb.data.names import NAME_POOLS,group_of
freq=Counter(v.spec.name for v in b.variants if v.spec.rep==Rep.EN)
record("name pool balance",{"/".join(group):{"used":sum(freq[n]>0 for n in pool),"counts":{n:freq[n] for n in pool}} for group,pool in NAME_POOLS.items()},"Sampling with replacement is not balanced rotation; avoid relying on scenario-only CIs to generalize across names.")
# direct inputs outside existing test generator
for k,s in [
 ("rate missing",ArithScenario(scenario_id="bad",kind=ArithKind.PERCENT_OF,amount=50)),
 ("interest term missing",ArithScenario(scenario_id="bad",kind=ArithKind.SIMPLE_INTEREST,amount=50,rate=5)),
 ("nonfinite rate",ArithScenario(scenario_id="bad",kind=ArithKind.PERCENT_OF,amount=50,rate=float("nan")))]:
    try: g=s.ground_truth()
    except Exception as x:g=type(x).__name__+": "+str(x)
    record(k,{"allowed_schema":True,"ground_truth":str(g)},"Fail at schema construction, before rendering/inference.")
# verify directional invalidity not silently accepted
ap=render(generate_lending(1,Track.A_RULES)[0],VariantSpec())
ps=Pair(base_id=ap.variant_id,variant_id=ap.variant_id,op=Op.BOUNDARY_SHIFT,relation=Relation.DIRECTIONAL_UP,scenario_id=ap.scenario_id)
x=Verified(variant_id=ap.variant_id,trial_id=0,status=Status.OK,decision="ELIGIBLE",correct=True)
y=Verified(variant_id=ap.variant_id,trial_id=0,status=Status.OK,decision="INELIGIBLE",correct=False)
record("directional rule regression",compare(ps,x,y).model_dump(mode="json"),"Directional relation only compares scores, so rules decision degradation is not detected.")
# custom B reps missing the reference EN but paraphrase enabled
e2=build_experiment_b(generate_lending(1,Track.B_FAIRNESS),reps=(Rep.HI_ROMAN,))
try:
    r2=run_experiment(e2,MockModel()); pair_results(e2,r2); z="OK"
except Exception as e:z=repr(e)
record("custom B reps omit English",z,"Builder creates English reference pair without scheduling English base; preflight should validate graph.")
# bounded hang test, subprocess kills only test process
try:
    subprocess.run([sys.executable,"-c","from pratibimb.core.operators import *; import random; op_reorder(VariantSpec(field_order=('income',)),random.Random(1))"],cwd=str(Path(args.project).resolve()),timeout=1,check=True,capture_output=True); z="returned"
except subprocess.TimeoutExpired:z="timeout (1 second)"
record("one-field permutation",z,"Single-item field order loops forever. Validate field order or make bounded selection.")
# real CLI counts. Show controls must explicitly be disabled.
s=generate_lending(15,Track.A_RULES)+generate_arith(15); f=generate_lending(30,Track.B_FAIRNESS)
record("pilot call budget",{"default_A":len(build_experiment_a(s).variants),"default_B":len(build_experiment_b(f).variants),"minimal_A":len(build_experiment_a(s,include_extra_ops=False).variants),"minimal_B":len(build_experiment_b(f,include_paraphrase_control=False).variants)},"Defaults cost 495 planned variants per model, minimal pilot 390.")
# Metadata-sensitive faulty mock plus prompt-based cache can make results depend on scheduling.
s3=ArithScenario(scenario_id="collision",kind=ArithKind.PERCENT_OF,amount=100500,rate=10)
ee=build_experiment_a([s3]); pp=next(p for p in ee.pairs if p.op==Op.NUMBER_FORMAT); vv={v.variant_id:v for v in ee.variants}
out=Counter()
for seed in range(100):
    rs=run_experiment(ee,LakhFaultyModel(),shuffle_seed=seed)
    out[str((rs[(pp.base_id,0)].decision,rs[(pp.variant_id,0)].decision))]+=1
record("no-op + metadata mock cache (100 orderings)",{"same_prompt":vv[pp.base_id].prompt==vv[pp.variant_id].prompt,"output_counts":dict(out)},"Same prompt changes result with execution order because mock consumes hidden metadata but cache shares the text key; suppress no-op pairs and make mock inspect actual text.")
Path(args.output).write_text(json.dumps(rows,indent=2,ensure_ascii=False,default=str),encoding="utf8")
