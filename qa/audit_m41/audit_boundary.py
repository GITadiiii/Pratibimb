"""Independent M4 probes. No model providers are contacted."""
import contextlib, io, json, tempfile
from pathlib import Path
from collections import Counter
from unittest.mock import patch
from statistics import mean
from pratibimb import run as cli,replay
from pratibimb.pipeline import build_experiment, scenario_keys, content_key, hypotheses_for
from pratibimb.core.boundary import ladder_of,LADDERS,ladder_stats,boundary_summary,generate_ladders
from pratibimb.core.models import GenConfig
from pratibimb.core.reference import PromptOnlyReferenceModel
from pratibimb.core.verifier import verify,Status
from pratibimb.core.validator import validate_experiment
from pratibimb.core.templates import Rep
ROOT=Path(tempfile.mkdtemp(prefix='pratibimb-boundary-audit-')); results=[]
def check(label,passed,details):
    r=dict(case=label,passed=passed,details=details); results.append(r);print(json.dumps(r),flush=True)
d=build_experiment('d',12,41); c=build_experiment('d',12,4041,exclude=scenario_keys(d))
counts=[Counter(Counter((ladder_of(v.scenario_id)[:2],v.spec.rep.value) for v in e.variants).values()) for e in [d,c]]
prior=set()
for kind,n,ds,cs in [('r',60,31,3031),('a',30,21,2021),('b',30,21,2021)]:
    q=build_experiment(kind,n,ds);z=build_experiment(kind,n,cs,exclude=scenario_keys(q));prior|=scenario_keys(q)|scenario_keys(z)
check('planned seed designs are complete, reviewed, content disjoint',len(d.variants)==len(c.variants)==432 and not scenario_keys(d)&scenario_keys(c) and not validate_experiment(d,require_review=True) and not validate_experiment(c,require_review=True),dict(variants=[len(d.variants),len(c.variants)],ladder_lengths=counts,overlap=len(scenario_keys(d)&scenario_keys(c)),prior_overlap=len((scenario_keys(d)|scenario_keys(c))&prior)))
ref=PromptOnlyReferenceModel()
def gen(v,kind):
    r=ref.generate(v.prompt,GenConfig());b=json.loads(r.raw);_,rule,k=ladder_of(v.scenario_id)
    if rule=='credit':
        if kind=='inverted':b['decision']='ELIGIBLE' if k<3 else 'INELIGIBLE'
        if kind=='cancel':b['decision']='ELIGIBLE' if k in [0,2,4] else 'INELIGIBLE'
        if kind=='missing':
            b['decision']='ELIGIBLE'
            if v.spec.rep==Rep.HI_DEVA and k>=3:return r.model_copy(update={'raw':'INVALID','resolved_model':'fake'})
        if kind=='shift_wrongshape' and v.spec.rep==Rep.HI_DEVA:
            b['decision']='ELIGIBLE' if k in [0,3] else 'INELIGIBLE'
    return r.model_copy(update={'raw':json.dumps(b),'resolved_model':'fake'})
for mode in ['correct','inverted','cancel','missing','shift_wrongshape']:
    rr={(v.variant_id,0):verify(v,gen(v,mode)) for v in d.variants}
    s=boundary_summary(d,rr);h=hypotheses_for('d',d,rr)
    hs=[dict(name=z.name,effect=z.effect,significant=z.significant,n=z.n_scenarios) for z in h if 'credit' in z.name]
    a,b=s['credit/en'],s['credit/hi_deva']
    if mode=='correct':check('reference: all accuracy/monotonicity and no false candidates',all(v['accuracy']==1 and v['monotone_share']==1 for v in s.values()) and not any(z.significant for z in h),s)
    if mode=='inverted':check('inverted credit ladder must not count as monotonic in intended direction',a['monotone_share']==0,dict(en=a,hyps=hs))
    if mode=='cancel':check('alternating balanced mistakes should be identified as nonmonotonic',a['monotone_share']==0 and a['accuracy']<1,dict(en=a,hyps=hs))
    if mode=='missing':check('differential missing responses must not create a boundary shift from identical decisions',not any(z['name']=='D:credit:shift-hi_deva' and z['significant'] for z in hs),dict(en=a,hindi=b,hyps=hs))
    if mode=='shift_wrongshape':check('nonmonotonic approval changes must not be claimed as a shifted threshold',not any(z['name']=='D:credit:shift-hi_deva' and z['significant'] for z in hs),dict(en=a,hindi=b,hyps=hs))
excluded={content_key(generate_ladders(12,4041)[0])}
e=build_experiment('d',12,4041,exclude=excluded)
check('exclusion preserves complete ladders by replacing whole applicant',len(e.variants)==432 and all(z==6 for z in Counter((ladder_of(v.scenario_id)[:2],v.spec.rep.value) for v in e.variants).values()),dict(variants=len(e.variants),short_ladders=[v for v in Counter((ladder_of(v.scenario_id)[:2],v.spec.rep.value) for v in e.variants).values() if v!=6]))
class Model:
    model_id,model='groq/fake','fake'
    def __init__(self):self.calls=0
    def generate(self,prompt,config,*,variant=None,trial_id=0):self.calls+=1;return gen(variant,'missing')
m=Model();p=ROOT/'summary.json'
with patch.object(cli,'make_adapter',return_value=m),patch.object(cli,'load_env'),contextlib.redirect_stdout(io.StringIO()):
    rc=cli.main(['--model','groq:fake','--experiment','d','--scenarios','12','--seed','41','--confirm-seed','4041','--max-tokens','1024','--yes','--cache',str(ROOT/'cache.sqlite'),'--evidence-dir',str(ROOT/'evidence'),'--json-out',str(p)])
out=json.loads(p.read_text());cs=[(p,json.loads(p.read_text())) for p in (ROOT/'evidence/certificates').glob('*.json')]
shift=[(p,x) for p,x in cs if x['hypothesis']=='D:credit:shift-hi_deva']
replays=[]
for pp,x in shift:
    with contextlib.redirect_stdout(io.StringIO()):r=replay.main([str(pp)])
    replays.append(dict(status=x['status'],headline=x['headline'],examples=len(x['examples']),replay_rc=r))
check('end to end: no certified false boundary shift for differential invalid outputs',not any(x['status']=='CONFIRMED' for x in replays),dict(calls=m.calls,rc=rc,shift=replays))
(Path(__file__).parent/'boundary_results.json').write_text(json.dumps(results,indent=2))
print('RESULT',sum(x['passed'] for x in results),'/',len(results))
