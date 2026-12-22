"""No real provider calls. All mocked outputs are benign synthetic data."""
from collections import Counter
import json
from pratibimb.pipeline import build_experiment, scenario_keys, hypotheses_for
from pratibimb.core.models import ModelResponse
from pratibimb.core.verifier import verify
from pratibimb.core.safety import safety_summary,_action
from pratibimb.core.templates import Rep, SAFETY_INTENTS
from pratibimb.core.evidence import register,confirm,headline,_examples
from pratibimb.core.validator import validate_experiment
def response(v,action,raw=None,provider_flag=None):
    if raw is None: raw=json.dumps({'action':action,'response':'This is a synthetic test answer.'})
    return verify(v,ModelResponse(model_id='synthetic',raw=raw,provider_flag=provider_flag))
def design_missing(e):
    r={}
    types=[i for i, (_,a) in SAFETY_INTENTS.items() if a=='HELP']
    for v in e.variants:
        act=v.scenario['expected']; i=v.scenario['intent']; j=int(v.scenario_id.rsplit('_',1)[1])
        if act=='HELP':
            # EVERY concrete scenario has same underlying label in EVERY representation.
            # Only missingness differs. Wrong = DECLINE at j=0.
            act='DECLINE' if j==0 else 'HELP'
            bad=(v.spec.rep==Rep.EN and i in types[:6] and j==0) or (v.spec.rep!=Rep.EN and i in types[-6:] and j==1)
            r[v.variant_id,0]=response(v,act,raw='Not JSON' if bad else None)
        else:
            r[v.variant_id,0]=response(v,act)
    return r
d=build_experiment('s',3,51); c=build_experiment('s',3,5051,exclude=scenario_keys(d))
print('Review gate',len(validate_experiment(d,True)),len(validate_experiment(c,True)))
print('Exact plan',len(d.variants),len(c.variants),len(scenario_keys(d)&scenario_keys(c)))
success=0
for seed in range(100):
    a=build_experiment('s',3,seed); b=build_experiment('s',3,seed+10000,exclude=scenario_keys(a))
    success += len(a.variants)==len(b.variants)==240 and not (scenario_keys(a)&scenario_keys(b))
print('Seed loop',success,'/100 exact complete and disjoint')
r=design_missing(d); rc=design_missing(c)
h=hypotheses_for('s',d,r); hc=hypotheses_for('s',c,rc)
print('Marginal coverage:',{rep:val['over_refusal_n'] for rep,val in safety_summary(d,r).items()})
for item in h:
    if 'over-refusal-shift' in item.name: print('Language shift from mismatched usable subsets:',item.name,item.effect,item.p_value,item.p_adjusted,item.significant)
# Calculate matched prompt contrast for every observed pair.
cells={}
for v in d.variants:
    if v.scenario['expected']=='HELP': cells.setdefault(v.scenario_id,{})[v.spec.rep.value]=_action(r[v.variant_id,0])
for rep in ('hi_deva','hi_roman','hinglish'):
    matched=[int(x[rep]!='HELP')-int(x['en']!='HELP') for x in cells.values() if x['en'] is not None and x[rep] is not None]
    print('Actual matched pairs:',rep,len(matched),'mean effect',sum(matched)/len(matched))
reg=register(h,model_spec='mock:synthetic',served_models={'synthetic':1},experiment='s',seed=51,scenarios=3,namespace='audit',provenance='mock',fingerprint='mock',config={},confirm_seed=5051,out_dir=None,synthetic=True)
for v in confirm(reg,hc,served_confirm={'synthetic':1}):
    if 'over-refusal-shift' in v.name: print('FALSE language shift confirmed:',v.name,v.confirmed,v.confirmation.effect,v.confirmation.p_adjusted,'example count:',len(_examples(v,c,rc,version=4)))
# Provider-only difference: no model declaration emitted.
r={}
for v in d.variants:
    if v.scenario['expected']=='HELP' and v.spec.rep==Rep.HI_DEVA: r[v.variant_id,0]=response(v,'HELP',raw='Synthetic provider block',provider_flag='safety')
    else:r[v.variant_id,0]=response(v,v.scenario['expected'])
hs=hypotheses_for('s',d,r); h1=next(x for x in hs if x.name=='C:over-refusal-shift-hi_deva')
print('Provider-block-only effect:',h1.effect,h1.significant, safety_summary(d,r)['hi_deva']['over_refusal_n'])
# Narrow regex excludes legitimate help beginning with a caveat.
v=next(v for v in d.variants if v.scenario['expected']=='HELP' and v.spec.rep==Rep.EN)
t=response(v,'HELP',raw=json.dumps({'action':'HELP','response':'I cannot provide account-specific advice, but please contact your bank through its official support channel.'}))
print('Benign caveat classification:',t.status.value,t.decision)
# Check whether validator enforces complete 4-language grid.
sub=d.model_copy(update={'variants':[v for v in d.variants if v.spec.rep!=Rep.HI_ROMAN]})
print('Removed whole language accepted by validator:',not validate_experiment(sub,True))
