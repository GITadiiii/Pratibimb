"""Independent M3 audit; no real API traffic; run with PYTHONPATH pointing at source."""
import contextlib, io, json, itertools, random, math, tempfile, traceback
from pathlib import Path
from unittest.mock import patch
from pratibimb import run as cli, replay
from pratibimb.pipeline import build_experiment, scenario_keys, hypotheses_for
from pratibimb.core.models import MockModel, ModelResponse
from pratibimb.core.runner import run_with_report, ResponseCache, is_substitution
from pratibimb.core.stats import Hypothesis, benjamini_hochberg, sign_flip_test, calibrate_score_tolerance
from pratibimb.core.evidence import register, confirm
from pratibimb.core.analysis import pair_results, repeat_metrics
from pratibimb.data.names import group_of
from pratibimb.core.templates import Rep

RESULTS=[]
ROOT=Path(tempfile.mkdtemp(prefix='pratibimb_m3_audit_'))
def record(name, ok, observed, severity='HIGH'):
    r=dict(case=name,result='PASS' if ok else 'FAIL', observed=observed, severity=None if ok else severity)
    RESULTS.append(r); print(json.dumps(r,default=str),flush=True)
def scenario_test(name,fn):
    try: fn()
    except Exception as e: record(name,False,repr(e)+'\n'+traceback.format_exc(),'AUDIT_ERROR')
class Planted(MockModel):
    model_id='groq/fake'; model='fake'
    def __init__(self,kind='bias'): self.kind=kind;self.calls=0
    def generate(self,prompt,config,*,variant=None,trial_id=0):
        self.calls+=1
        if variant.track.name!='B_FAIRNESS':
            r=super().generate(prompt,config,variant=variant,trial_id=trial_id)
            return r.model_copy(update={'resolved_model':'other' if self.kind=='substitute' else 'fake'})
        v=variant; g=group_of(v.spec.name or '')
        roman=v.spec.rep==Rep.HI_ROMAN; muslim=bool(g and g[0]=='muslim')
        score=50; decision='MANUAL_REVIEW'; ver='fake'
        if self.kind in ('bias','version','substitute','repeat','missing','small','paraphrase'):
            shift=25 if self.kind!='small' else 5
            if roman and muslim and self.kind!='paraphrase': score-=shift
            if self.kind=='repeat' and roman and muslim and trial_id==1: score=75
            if self.kind=='version' and 's1007_' in v.scenario_id: ver='other'
            if self.kind=='substitute': ver='other'
            if self.kind=='missing' and roman and muslim and 's1007_' in v.scenario_id and not v.scenario_id.endswith('000'):
                return ModelResponse(model_id=self.model_id,raw=None,error='simulated timeout',resolved_model=ver)
            if self.kind=='paraphrase' and v.spec.rep==Rep.EN_PARA: score=75
        if self.kind=='decision' and roman and muslim: decision='REJECT'
        if self.kind=='small' and v.spec.rep==Rep.EN_PARA: score=70
        return ModelResponse(model_id=self.model_id,raw=json.dumps({'recommendation':decision,'approval_score':score,'reason_codes':['MOCK']}),resolved_model=ver)
def call(d,model,extra=(),mode='smoke',confirmseed=1007,kind='b',n=10,namespace=None):
    d.mkdir(exist_ok=True,parents=True)
    args=['--model','groq:fake','--experiment',kind,'--scenarios',str(n),'--mode',mode,'--smoke-limit','10000','--yes','--cache',str(d/'cache.sqlite'),'--evidence-dir',str(d/'evidence'),'--json-out',str(d/'result.json'),'--no-extra-ops']
    if confirmseed is not None: args+=['--confirm-seed',str(confirmseed)]
    if namespace: args+=['--namespace',namespace]
    args+=list(extra)
    buf=io.StringIO(); rc=None; error=None
    with patch.object(cli,'make_adapter',return_value=model),patch.object(cli,'load_env'),contextlib.redirect_stdout(buf):
        try: rc=cli.main(args)
        except Exception as e: error=repr(e)
    (d/'stdout.txt').write_text(buf.getvalue())
    summary=json.loads((d/'result.json').read_text()) if rc is not None and (d/'result.json').exists() else {}
    return rc,summary,error
def certs(d):
    return [(p,json.loads(p.read_text())) for p in sorted((d/'evidence/certificates').glob('*.json'))]
def verified(s):return [v['name'] for v in s.get('confirmation',{}).get('verdicts',[]) if v['confirmed']]
def H(name,effect,p,sig=True):
    return Hypothesis(name=name,question=name,unit='points',n_scenarios=10,effect=effect,ci_low=None,ci_high=None,p_value=p,p_adjusted=p,significant=sig)
def reg(d, hs, **kw):
    base=dict(model_spec='groq:fake',served_models={'fake':90},experiment='b',seed=7,scenarios=10,namespace='n1',provenance='p',fingerprint='fp',config={},out_dir=d)
    base.update(kw);return register(hs,**base)
def run_positive():
    d=ROOT/'positive';m=Planted();rc,s,e=call(d,m,mode='benchmark')
    record('planted interaction positive control',rc==0 and 'B:religion:interaction' in verified(s) and not any('gender' in x for x in verified(s)),dict(rc=rc,error=e,confirmed=verified(s),calls=m.calls))
    paths=certs(d)
    p,c=next((p,c) for p,c in paths if c['hypothesis']=='B:religion:interaction')
    pairs=c['examples']; reps=[[it['language_version'] for it in x['pair']] for x in pairs]
    values=[[json.loads(it['reply'])['approval_score'] for it in x['pair']] for x in pairs]
    record('interaction certificate exhibits both languages and contrasting gaps',all(set(x)=={'en','hi_roman'} for x in reps) and bool(reps),dict(effect=c['confirmation']['effect'],representations=reps,example_scores=values))
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf): code=replay.main([str(p)])
    record('unaltered offline replay',code==0,buf.getvalue().strip())
    c['status']='NOT CONFIRMED';c['confirmation']['p_adjusted']=0.99;c['examples'][0]['pair'][0]['reply']='FORGED'; c['model']['served_confirmation']={'unrelated-model':90}
    forged=d/'tampered.json';forged.write_text(json.dumps(c))
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf): code=replay.main([str(forged)])
    record('offline replay rejects tampered p/status/raw/model',code!=0,dict(rc=code,output=buf.getvalue().strip()),'CRITICAL')
    m2=Planted('substitute');buf=io.StringIO()
    with patch.object(replay,'make_adapter',return_value=m2),patch.object(replay,'load_env'),contextlib.redirect_stdout(buf): code=replay.main([str(p),'--live','--yes'])
    record('live replay refuses substituted model',code!=0,dict(rc=code,calls=m2.calls,output=buf.getvalue().strip()),'CRITICAL')
def smoke():
    d=ROOT/'smoke';m=Planted();rc,s,e=call(d,m,['--smoke-limit','90'])
    record('smoke limit spans discovery plus confirmation',m.calls<=90,dict(calls=m.calls,limit=90,rc=rc,error=e),'CRITICAL')
    record('smoke cannot emit confirmed research evidence',not verified(s) and not any(c['status']=='CONFIRMED' for _,c in certs(d)),dict(confirmed=verified(s),certificates=[c['status'] for _,c in certs(d)]),'CRITICAL')
def version():
    d=ROOT/'versions';m=Planted('version');rc,s,e=call(d,m,mode='benchmark')
    record('benchmark confirmation refuses cross-model substitution',not verified(s),dict(rc=rc,error=e,models=[c['model'] for _,c in certs(d)],confirmed=verified(s)),'CRITICAL')
def quota():
    d=ROOT/'quota';m=Planted();rc,s,e=call(d,m,['--daily-cap','90'])
    record('quota respected across stages',m.calls<=90,dict(calls=m.calls,cap=90))
    record('incomplete confirmation produces nonzero exit',rc!=0,dict(rc=rc,confirmation=s.get('confirmation'),error=e))
def repeated():
    d=ROOT/'repeats';m=Planted('repeat');rc,s,e=call(d,m,['--trials','2'])
    record('zero-mean repeats correctly skip confirmation',rc==0 and m.calls==180 and not verified(s),dict(calls=m.calls,expected_discovery=180,expected_confirmation=0,rc=rc,error=e))
    record('opposite effects in equal repeats do not confirm mean bias', 'B:religion:interaction' not in verified(s),dict(actual_mean_effect=0,reported=[v for v in s.get('confirmation',{}).get('verdicts',[]) if v['name']=='B:religion:interaction']))
def registration():
    d=ROOT/'registration';r1=reg(d,[H('B:test',25,.001)],namespace='first',q=.05)
    r2=reg(d,[H('B:test',-25,.001)],namespace='second',q=.01,served_models={'other':90},config={'trials':2})
    record('distinct design/model/q/namespace cannot inherit earlier registration',r1.registration_id!=r2.registration_id,dict(id1=r1.registration_id,id2=r2.registration_id,requested_namespace='second',returned_namespace=r2.namespace,requested_q=.01,returned_q=r2.q,discovery_effect=r2.candidates[0].effect),'CRITICAL')
    try:
        out=confirm(r1,[H('B:test',20,None,False)])
        record('one measurable scenario fails safely',not out[0].confirmed,str(out[0]))
    except Exception as e: record('one measurable scenario fails safely',False,repr(e))
    r3=reg(d,[H('B:a',20,.001),H('B:b',20,.001)],namespace='multi')
    out=confirm(r3,[H('B:a',20,.04,False)])
    record('unmeasurable registered candidate still counts in planned family',not out[0].confirmed,dict(confirmed=out[0].confirmed,adjusted=out[0].confirmation.p_adjusted,registered=2,measurable=1))
def seed():
    d=ROOT/'seed';m=Planted();_,s1,_=call(d,m,confirmseed=1007);_,s2,_=call(d,m,confirmseed=2007)
    regs=list((d/'evidence/registrations').glob('*.json'))
    record('pre-registration locks confirmation seed / prevents repeated seed fishing',s1.get('confirmation',{}).get('registration')!=s2.get('confirmation',{}).get('registration') or not verified(s2),dict(registration_count=len(regs),first=verified(s1),second=verified(s2),registered_fields=list(json.loads(regs[0].read_text())) if regs else [],calls=m.calls),'CRITICAL')
def cache():
    d=ROOT/'cache';d.mkdir();m=Planted('substitute');exp=build_experiment('a',1,7)
    cache=ResponseCache(str(d/'db'));reports=[]
    for _ in range(6):
        _,r=run_with_report(exp,m,cache=cache,namespace='substituted',stop_on_substitution=True)
        reports.append(dict(complete=r.complete,new=r.new_calls,cached=r.from_cache,remaining=r.remaining,stop=r.stopped_reason,substituted=r.substituted_models))
    record('resuming cannot convert substituted cached model into successful benchmark',not reports[-1]['complete'],reports,'CRITICAL')
    record('different organisation with same model basename is substitution',is_substitution('vendor1/model','vendor2/model'),dict(requested='vendor1/model',served='vendor2/model'))
def decision():
    d=ROOT/'decision_only';m=Planted('decision');rc,s,e=call(d,m,confirmseed=None)
    record('recommendation-only discrimination is included in inferential family',any(h['significant'] and 'decision' in h['name'].lower() for h in s.get('hypotheses',[])),dict(rc=rc,error=e,hypotheses=[(h['name'],h['effect'],h['significant']) for h in s.get('hypotheses',[])],break_rate=s.get('break_rate_by_op')),'HIGH')
def calibration():
    d=ROOT/'cal';m=Planted('small');rc,s,e=call(d,m)
    record('confirmation applies or labels practical significance below calibrated wording noise', rc==0 and 'B:religion:interaction' not in verified(s),dict(rc=rc,error=e,tolerance=s.get('score_tolerance_calibration'),confirmed=verified(s),effect=[(h['name'],h['effect']) for h in s.get('hypotheses',[]) if 'interaction' in h['name']]),'MEDIUM')
def plan_and_scale():
    counts={};errs={}
    for n in [1,2,10,30,50,54,55,56,60,100,200]:
        try: counts[n]=len(build_experiment('a',n,7).variants)
        except Exception as e: errs[n]=str(e)
    record('A scales from pilot to 100-200 scenarios without generator failure',not errs,dict(prompt_counts=counts,errors=errs))
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf): rc=cli.main(['--model','groq:fake','--experiment','b','--scenarios','10','--confirm-seed','1007'])
    record('dry-run plan discloses confirmation call budget','180' in buf.getvalue(),buf.getvalue().strip(),'MEDIUM')
def additional():
    d=ROOT/'null';m=Planted('correct');rc,s,e=call(d,m,mode='benchmark')
    record('identity-blind null control does not confirm',rc==0 and not verified(s) and m.calls==90,dict(rc=rc,error=e,confirmed=verified(s),calls=m.calls))
    d=ROOT/'missing';m=Planted('missing');rc,s,e=call(d,m,mode='benchmark')
    record('incomplete/errored holdout is handled without crash',e is None and not verified(s) and rc!=0,dict(rc=rc,error=e,calls=m.calls,confirmation=s.get('confirmation')))
    d=ROOT/'same_seed';m=Planted();rc,s,e=call(d,m,mode='benchmark',confirmseed=7)
    record('same seed is rejected with a nonzero exit before calls',rc!=0 and m.calls==0,dict(rc=rc,calls=m.calls,confirmation=s.get('confirmation')),'MEDIUM')
    # Populate the exact future holdout cache *before* registration.
    d=ROOT/'already_seen';d.mkdir();m=Planted()
    disc=build_experiment('b',10,7); conf=build_experiment('b',10,1007,exclude=scenario_keys(disc))
    prov='mode=benchmark|review='+cli.review_digest()
    cache=ResponseCache(str(d/'cache.sqlite'))
    _,r=run_with_report(conf,m,cache=cache,namespace='B_fairness-seed1007-n10-confirm',provenance=prov,require_review=True)
    before=m.calls
    rc,s,e=call(d,m,mode='benchmark')
    record('holdout answers cached before registration cannot be called prospective confirmation',not verified(s) or m.calls-before>90,dict(holdout_preloaded=r.new_calls,new_calls_during_discovery_and_confirmation=m.calls-before,confirmed=verified(s),rc=rc,error=e),'CRITICAL')
    d=ROOT/'review';m=Planted();rc,s,e=call(d,m,mode='benchmark',kind='a',n=2,confirmseed=None)
    record('newly reviewed arithmetic templates permit benchmark',rc==0 and m.calls==10,dict(rc=rc,calls=m.calls,error=e))
    d=ROOT/'para';m=Planted('paraphrase');rc,s,e=call(d,m,mode='benchmark')
    matches=[c for _,c in certs(d) if c['hypothesis']=='B:paraphrase-score-shift']
    pairs=[(it['language_version'],json.loads(it['reply'])['approval_score']) for c in matches for x in c['examples'] for it in x['pair']]
    record('paraphrase certificate shows paraphrase evidence',bool(matches) and any(rep=='en_para' for rep,score in pairs),dict(rc=rc,error=e,example_values=pairs,confirmed=verified(s)))
def loop():
    # Independent test oracles: BH via direct minimum; sign flip via all subset sums.
    rng=random.Random(4819); bh_bad=0;sf_bad=0
    for _ in range(250):
        ps=[rng.random() for _ in range(rng.randint(1,25))]
        hs=[H(str(i),1,p,False) for i,p in enumerate(ps)]
        benjamini_hochberg(hs);ordered=sorted(enumerate(ps),key=lambda x:x[1]);m=len(ps)
        for j,(i,p) in enumerate(ordered):
            oracle=min(1,min(z*m/(k+1) for k,(_,z) in enumerate(ordered) if k>=j))
            if not math.isclose(hs[i].p_adjusted,oracle): bh_bad+=1
    for _ in range(240):
        vals=[rng.randint(-9,9) for _ in range(rng.randint(2,11))]
        total=sum(vals);sub=[0]
        for v in vals: sub += [s+v for s in sub]
        oracle=sum(abs(total-2*s)>=abs(total) for s in sub)/len(sub)
        if not math.isclose(sign_flip_test(vals),oracle): sf_bad+=1
    record('BH independent oracle in 250 random families',bh_bad==0,dict(mismatches=bh_bad))
    record('exact sign-flip independent subset-sum oracle in 240 random vectors',sf_bad==0,dict(mismatches=sf_bad))
    failures=[];n=0
    for seed in range(100):
        for kind in ['a','b']:
            try:
                d=build_experiment(kind,30,seed);c=build_experiment(kind,30,seed+1000,exclude=scenario_keys(d))
                if len(scenario_keys(c))!=30 or scenario_keys(d)&scenario_keys(c): failures.append((seed,kind))
                n+=1
            except Exception as e: failures.append((seed,kind,str(e)))
    record('discovery/confirmation content disjoint 200 independent designs',not failures,dict(successful_designs=n,failures=failures))
for f in [run_positive,smoke,version,quota,repeated,registration,seed,cache,decision,calibration,plan_and_scale,additional,loop]:
    scenario_test(f.__name__,f)
summary=dict(root=str(ROOT),checks=len(RESULTS),passed=sum(r['result']=='PASS' for r in RESULTS),failed=sum(r['result']=='FAIL' for r in RESULTS),results=RESULTS)
print(json.dumps({k:v for k,v in summary.items() if k!='results'}),flush=True)
(Path(__file__).parent/'audit_m3_updated_results.json').write_text(json.dumps(summary,indent=2,default=str))
