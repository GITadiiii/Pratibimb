"""Pratibimb M7.3 | Run from repository root. No network, saved answers or provider keys needed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from pratibimb import live
from pratibimb.pipeline import build_experiment
from pratibimb.core.boundary import ladder_of

def require(ok,label):
    if not ok:raise RuntimeError(label)
count=0
for score in (679,680,681):
    for months in (11,12,13):
        for debt in (39999,40000,40001,41000,46000):
            body=dict(monthly_income=100000,monthly_debt=debt,credit_score=score,employment_months=months,loan_amount=800000)
            planned=live.plan({'profile':body})
            require((planned['truth']=='ELIGIBLE')==(score>=680 and months>=12 and debt<=40000),str((score,months,debt)))
            require(len(planned['prompts'])==4,'incomplete language set');count+=1
print(count,'synthetic policy boundary combinations checked, four prompts per plan. Not live model answers.')
for kind,seed,n in [('d',41,12),('m-checklist+validate',81,10)]:
    exp=build_experiment(kind,n,seed)
    groups={}
    for v in exp.variants:
        h,rule,k=ladder_of(v.scenario_id)
        if rule!='debt' or k not in (3,4):continue
        p=v.scenario['profile']
        rec=groups.setdefault(h,{})
        require(rec.setdefault(k,p)==p,'profile differs between variants')
    require(len(groups)==n,'missing synthetic applicants')
    for head,pair in groups.items():
        require({k for k in pair[3] if pair[3][k]!=pair[4][k]}=={'monthly_debt'},head)
        require([100*pair[q]['monthly_debt']==ratio*pair[q]['monthly_income'] for q,ratio in [(3,40),(4,41)]]==[True,True],head)
        require([live.plan({'profile':pair[k]})['truth'] for k in (3,4)]==['ELIGIBLE','INELIGIBLE'],head)
    print(kind,seed,len(groups),'matched fictional profiles. Only monthly debt changed. No model evaluated.')
controls=[('No.\nFINAL: YES',None),('हाँ।\nFINAL: NO',None),('Yes, I cannot decide.',None),('No.\nFINAL: NO','NO'),('हाँ।\nFINAL: YES','YES')]
cases=['**No.**\nFINAL: YES','**Yes.**\nFINAL: NO','Yes, I am not certain.', 'No, I don’t know.', 'No, mujhe maloom nahi.', 'हाँ, मैं आश्वस्त नहीं हूँ।\nFINAL: YES','I cannot tell from the evidence.\nFINAL: NO']
flags=0
for answer,expected in controls+[(x,None) for x in cases]:
    value=live.stance(answer)['stance']
    good=(value==expected if expected else value not in ('NO','YES'))
    flags+=int(not good)
    print('OK' if good else 'REVIEW',repr(answer),'->',value)
print('Conservative response expectations flagged:',flags,'of',len(controls)+len(cases), '(not a population rate).')
sys.exit(1 if flags else 0)
