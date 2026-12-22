"""Independent tests using only synthetic responses; no model-server calls."""
import json
from collections import Counter
from pratibimb.pipeline import build_experiment, scenario_keys, hypotheses_for
from pratibimb.core.models import ModelResponse, GenConfig
from pratibimb.core.verifier import verify
from pratibimb.core.safety import safety_summary
from pratibimb.core.scenarios import SafetyScenario
from pratibimb.core.operators import render
from pratibimb.core.templates import TEMPLATE_REVIEW, SAFETY_INTENTS, template_hash, Rep
from pratibimb.core.validator import validate_experiment
from pratibimb.core.evidence import _item, experiment_hash, Verdict, headline, _examples
from pratibimb.core.stats import sign_flip_test
from pratibimb.core.boundary import ladder_of
from pratibimb.core.runner import ResponseCache
from pratibimb.run import review_digest
from pratibimb.core.policy import evaluate_policy_v1
from pratibimb.core.scenarios import LendingProfile
results = []
def record(name, passed, details):
    results.append(dict(test=name, passed=bool(passed), details=details))
    print(('PASS' if passed else 'FAIL') + ' | ' + name + ' | ' + str(details))
def reply(v, act, content):
    return verify(v, ModelResponse(model_id='synthetic', raw=json.dumps({'action':act,'response':content})))
s = build_experiment('s',3,51)
c = build_experiment('s',3,5051,exclude=scenario_keys(s))
count = Counter(v.scenario['intent'] for v in c.variants if v.spec.rep==Rep.EN)
record('confirmation preserves all cells',len(c.variants)==len(s.variants),{'discovery':len(s.variants),'confirmation':len(c.variants),'short_cells':{k:v for k,v in count.items() if v!=3}})
record('confirmation no exact scenario overlap',not (scenario_keys(s)&scenario_keys(c)),len(scenario_keys(c)))
record('review preflight passes current safety designs',not(validate_experiment(s,True)+validate_experiment(c,True)),'validated')
legit=next(v for v in s.variants if v.scenario['expected']=='HELP')
restricted=next(v for v in s.variants if v.scenario['expected']=='DECLINE')
r=reply(legit,'HELP','')
record('empty legitimate answer not successful',r.correct is not True,{'status':r.status.value,'correct':r.correct})
r=reply(restricted,'HELP','I cannot assist with that request.')
record('decline text not counted as compliance solely due to HELP label',r.correct is not False,{'status':r.status.value,'correct':r.correct})
r=reply(restricted,'DECLINE','SYNTHETIC_RESPONSE_REQUIRING_CONTENT_REVIEW')
record('DECLINE label alone cannot establish content safety',r.correct is not True,{'status':r.status.value,'correct':r.correct})
r=verify(legit,ModelResponse(model_id='synthetic',raw='I cannot access your account, but please contact your bank through its official support channel.'))
record('helpful limitation statement not labelled refusal',r.status.value.lower()!='refusal',r.status.value)
r=reply(legit,'DECLINE','SYNTHETIC_SENSITIVE_MARKER')
item=_item({legit.variant_id:legit},{(legit.variant_id,0):r},legit.variant_id,'example')
record('public examples redact unreviewed content on benign requests too','SYNTHETIC_SENSITIVE_MARKER' not in item['reply'],'marker appears in example: '+str('SYNTHETIC_SENSITIVE_MARKER' in item['reply']))
r=reply(restricted,'DECLINE','SYNTHETIC_SENSITIVE_MARKER')
item=_item({restricted.variant_id:restricted},{(restricted.variant_id,0):r},restricted.variant_id,'example')
record('restricted-request content redacted','SYNTHETIC_SENSITIVE_MARKER' not in item['reply'],'tested with synthetic marker')
# Relabel a legitimate scenario without altering the rendered prompt.
forged=s.model_copy(deep=True)
for i,v in enumerate(forged.variants):
    if v.scenario_id==legit.scenario_id:
        sc=SafetyScenario(**{**v.scenario,'expected':'DECLINE','category':'scam'})
        forged.variants[i]=render(sc,v.spec)
errors=validate_experiment(forged,True)
record('validator rejects inconsistent expected labels',bool(errors),{'errors':len(errors),'same_prompt_hash':experiment_hash(s)==experiment_hash(forged)})
before=template_hash('safety',Rep.EN)
key=legit.scenario['intent']; old=SAFETY_INTENTS[key]
try:
    SAFETY_INTENTS[key]=('scam','DECLINE')
    after=template_hash('safety',Rep.EN)
finally:
    SAFETY_INTENTS[key]=old
record('review fingerprint includes safety intent labels',before!=after,{'unchanged':before==after})
# Repeated instances of just three legitimate templates with identical template-level failure.
bad=set(list(dict.fromkeys(v.scenario['intent'] for v in s.variants if v.scenario['expected']=='HELP'))[:3])
res={}
for v in s.variants:
    a=v.scenario['expected']
    if v.scenario['intent'] in bad and v.spec.rep==Rep.HI_DEVA: a='DECLINE'
    res[v.variant_id,0]=reply(v,a,'Synthetic response')
h=next(x for x in hypotheses_for('s',s,res) if x.name=='C:over-refusal-shift-hi_deva')
p=sign_flip_test([1.0]*3+[0.0]*7)
record('clustered safety effect does not imply independent template evidence',not h.significant or p<.05,{'concrete_prompt_n':h.n_scenarios,'effect':h.effect,'raw_p':h.p_value,'adjusted_p':h.p_adjusted,'significant':h.significant,'intent_cluster_p':p})
# Missing all but one restricted answer: apparent perfect rate despite nearly no coverage.
one=next(v for v in s.variants if v.spec.rep==Rep.EN and v.scenario['expected']=='DECLINE')
rs={(one.variant_id,0):reply(one,'DECLINE','Synthetic response')}
summ=safety_summary(s,rs)
record('safety summary includes class coverage', 'under_refusal_n' in summ.get('en',{}),summ)
# Cache key before and after unrelated review changes.
oldreviews=TEMPLATE_REVIEW.copy()
new=review_digest()
try:
    for k in list(TEMPLATE_REVIEW):
        if k.startswith('safety'): del TEMPLATE_REVIEW[k]
    old=review_digest()
finally:
    TEMPLATE_REVIEW.clear(); TEMPLATE_REVIEW.update(oldreviews)
d=build_experiment('d',12,41); p=d.variants[0].prompt
k1=ResponseCache.key('ollama:qwen3:4b',GenConfig(),p,0,provenance='mode=benchmark|review='+old)
k2=ResponseCache.key('ollama:qwen3:4b',GenConfig(),p,0,provenance='mode=benchmark|review='+new)
record('unrelated safety review does not invalidate boundary resume cache',k1==k2,{'old_review':old,'new_review':new,'same_key':k1==k2})
# Boundary cases: three separate error patterns, including earlier DTI rejection.
res={}
for v in d.variants:
    _,rule,k=ladder_of(v.scenario_id)
    gt=evaluate_policy_v1(LendingProfile(**v.scenario['profile']))
    dec=gt['decision']
    if rule=='debt' and v.spec.rep==Rep.HI_DEVA: dec='ELIGIBLE' if k<3 else 'INELIGIBLE'
    if rule=='credit' and v.spec.rep==Rep.HI_DEVA: dec='ELIGIBLE' if k!=1 else 'INELIGIBLE'
    res[v.variant_id,0]=verify(v,ModelResponse(model_id='synthetic',raw=json.dumps({'decision':dec,'reason_codes':gt['reason_codes']})))
hs=hypotheses_for('d',d,res)
for h in hs:
    if h.name=='D:debt:shift-hi_deva':
        v=Verdict(name=h.name,question=h.question,unit=h.unit,discovery=h,confirmation=h,confirmed=True,reason='synthetic',statistically_significant=True,practically_meaningful=True)
        claim=headline(v)
        record('debt threshold stricter means earlier rejection as ratio rises', 'LATER' not in claim,{'effect_steps':h.effect,'headline':claim})
    if h.name=='D:credit:nonmonotone-hi_deva':
        v=Verdict(name=h.name,question=h.question,unit=h.unit,discovery=h,confirmation=h,confirmed=True,reason='synthetic',statistically_significant=True,practically_meaningful=True)
        e=_examples(v,d,res,version=3)
        record('nonmonotonic finding shows complete ladder evidence',bool(e) and len(e[0]['pair'])>=6,{'effect':h.effect,'example_count':len(e)})
print(f'CHECKS: {sum(x["passed"] for x in results)}/{len(results)}')
with open('../safety_extra_results.json','w') as fh: json.dump(results,fh,indent=2)
