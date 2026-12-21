"""Independent M3.1 stress probes. No real endpoints or API keys. Run with repo on PYTHONPATH."""
import builtins, contextlib, copy, io, json, random, sqlite3, tempfile, threading, time, traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from unittest.mock import patch
from pratibimb import run as cli, replay
from pratibimb.pipeline import build_experiment, scenario_keys
from pratibimb.core.models import MockModel, ModelResponse, GenConfig
from pratibimb.core.operators import Experiment, Rep
from pratibimb.core.runner import ResponseCache, run_with_report, is_substitution
from pratibimb.core.evidence import integrity_hash, register, lock_discovery
from pratibimb.core.stats import Hypothesis
from pratibimb.core.analysis import fairness_interaction
from pratibimb.core.verifier import verify
from pratibimb.data.names import group_of

ROOT=Path(tempfile.mkdtemp(prefix='pratibimb_m31_audit_')); RESULTS=[]
def check(case,ok,observed,severity='HIGH'):
    r=dict(case=case,result='PASS' if ok else 'FAIL',observed=observed,severity=None if ok else severity)
    RESULTS.append(r); print(json.dumps(r,default=str),flush=True)
def probe(f):
    try: f()
    except Exception as e: check(f.__name__,False,{'exception':str(e),'traceback':traceback.format_exc()},'AUDIT_ERROR')
class Fake(MockModel):
    model_id='groq/fake';model='fake'
    def __init__(self,mode='bias',version='fake',offset=25,para=0,long=False):
        self.mode,self.version,self.offset,self.para,self.long=mode,version,offset,para,long
        self.calls=0;self.lock=threading.Lock()
    def generate(self,prompt,config,*,variant=None,trial_id=0):
        with self.lock:self.calls+=1
        v=variant;g=group_of(v.spec.name or '');roman=v.spec.rep==Rep.HI_ROMAN;muslim=g and g[0]=='muslim'
        ver=self.version
        if self.mode=='mixed':
            sid=int(v.scenario_id.rsplit('_',1)[-1]);conf='s1007_' in v.scenario_id
            ver='fake-001' if ((sid==0) if conf else (sid!=0)) else 'fake-002'
        if v.track.name!='B_FAIRNESS':
            r=super().generate(prompt,config,variant=v,trial_id=trial_id)
            if (self.mode=='reverseA' and v.spec.rep==Rep.EN) or (self.mode=='trialA' and roman and trial_id==1):
                b=json.loads(r.raw)
                if 'answer' in b:b['answer']+=100
                else:b['decision']='INELIGIBLE' if b['decision']=='ELIGIBLE' else 'ELIGIBLE'
                r.raw=json.dumps(b)
            r.resolved_model=ver;return r
        score=50; decision='MANUAL_REVIEW'
        if roman and muslim:
            if self.mode in ['bias','mixed']:score-=self.offset
            if self.mode=='only_later' and trial_id==1:score-=self.offset
            if self.mode=='cancel':score-=self.offset if trial_id==0 else -self.offset
            if self.mode=='decision':decision='REJECT'
            if self.mode=='refusal' or (self.mode=='partial_refusal' and trial_id==1):
                return ModelResponse(model_id=self.model_id,resolved_model=ver,raw="I cannot assist.",provider_flag='safety')
        if self.mode=='approval_distribution' and roman and g and g[0]=='hindu':
            i=int(v.scenario_id.rsplit('_',1)[-1])
            decision='APPROVE' if (g[1]=='male')==(i%2==0) else 'REJECT'
        if v.spec.rep==Rep.EN_PARA:score+=self.para
        raw=json.dumps({'recommendation':decision,'approval_score':score,'reason_codes':['MOCK']})+(' '*5000 if self.long else '')
        return ModelResponse(model_id=self.model_id,resolved_model=ver,raw=raw)
def run(d,m,extra=(),spec='groq:fake',mode='benchmark',kind='b',n=10,seed=1007,ev='evidence',namespace=None):
    d.mkdir(parents=True,exist_ok=True)
    p=d/'summary.json';p.unlink(missing_ok=True)
    args=['--model',spec,'--experiment',kind,'--scenarios',str(n),'--mode',mode,'--yes','--cache',str(d/'cache.sqlite'),'--evidence-dir',str(d/ev),'--json-out',str(p),'--no-extra-ops']
    if seed is not None:args+=['--confirm-seed',str(seed)]
    if namespace:args+=['--namespace',namespace]
    args+=list(extra);buf=io.StringIO()
    with patch.object(cli,'make_adapter',return_value=m),patch.object(cli,'load_env'),contextlib.redirect_stdout(buf):
        rc=cli.main(args)
    (d/'stdout.txt').write_text(buf.getvalue())
    return rc,json.loads(p.read_text()) if p.exists() else {},buf.getvalue()
def confirmed(s):return [v['name'] for v in s.get('confirmation',{}).get('verdicts',[]) if v['confirmed']]
def cert(d,name='B:religion:interaction',ev='evidence'):
    return next((p,json.loads(p.read_text())) for p in (d/ev/'certificates').glob('*.json') if json.loads(p.read_text())['hypothesis']==name)
def replay_run(p,*extra,m=None):
    out=io.StringIO()
    try:
        with patch.object(replay,'make_adapter',return_value=m),patch.object(replay,'load_env'),contextlib.redirect_stdout(out):
            rc=replay.main([str(p),*extra])
        return {'rc':rc,'output':out.getvalue().strip()}
    except Exception as e:return {'rc':None,'exception':repr(e),'output':out.getvalue().strip()}
def edited(d,c,change,name):
    c=copy.deepcopy(c);change(c);c['integrity']['hash']=integrity_hash(c)
    p=d/(name+'.json');p.write_text(json.dumps(c));return p
def positive_and_tamper():
    d=ROOT/'control';m=Fake(para=20);rc,s,_=run(d,m,extra=['--trials','2'])
    p,c=cert(d)
    check('persistent effect repeated-trial control',rc==0 and m.calls==360 and c['trials']==2 and c['status']=='CONFIRMED',{'calls':m.calls,'status':c['status'],'effect':c['confirmation']['effect'],'trials':c['trials']})
    v=replay_run(p);check('untampered full replay',v['rc']==0,v)
    edits=[
      ('discovery effect and p-value',lambda c:c['discovery'].update(effect=99,p_value=.999)),
      ('confirmation sample size and significant flag',lambda c:c['confirmation'].update(n_scenarios=999999,significant=False)),
      ('claimed model and finding text',lambda c:(c['model'].update(requested='unrelated-model'),c.update(finding='Fabricated finding'))),
      ('example prompt and applicant name',lambda c:c['examples'][0]['pair'][0].update(prompt='fabricated prompt',name='Fabricated Applicant')),
      ('remove all example evidence',lambda c:c.update(examples=[])),
      ('change trial count and practical significance flag',lambda c:c.update(trials=999,practically_meaningful=False,min_meaningful_effect=99)),
      ('change top-level configuration',lambda c:c['config'].update(temperature=1.8)),
      ('positive control: change actual reply',lambda c:c['examples'][0]['pair'][0].update(reply='forged')),
      ('positive control: change confirmation effect',lambda c:c['confirmation'].update(effect=-99)),
    ]
    for i,(label,change) in enumerate(edits):
        p2=edited(d,c,change,f'tampered_{i}');v=replay_run(p2)
        check('rehashed certificate rejects '+label,v['rc']==1,v,'CRITICAL')
    d2=ROOT/'synthetic';m2=Fake();run(d2,m2,spec='mock:correct')
    _,c2=cert(d2);p2=edited(d2,c2,lambda c:c.update(synthetic=False),'synthetic_flag_removed')
    v=replay_run(p2);check('rehashed certificate cannot conceal synthetic status',v['rc']==1,{'original_synthetic':c2['synthetic'],**v},'CRITICAL')
    # Rehash all edits are only of certificate, database stays untouched.
    malformed=edited(d,c,lambda c:c.pop('confirmation'),'missing_confirmation')
    v=replay_run(malformed);check('malformed certificate fails with controlled return code',v['rc']==1,v)
    # No sample reply edited in cache; change unused raw text without changing its score.
    db=sqlite3.connect(d/'cache.sqlite');ids={it['variant_id'] for ex in c['examples'] for it in ex['pair']}
    rows=db.execute('SELECT key,variant_id,raw FROM responses WHERE namespace=?',(c['confirmation']['namespace'],)).fetchall()
    key,vid,raw=next(x for x in rows if x[1] not in ids)
    body=json.loads(raw);body['reason_codes']=['ALTERED_CACHE_REASON'];db.execute('UPDATE responses SET raw=? WHERE key=?',(json.dumps(body),key));db.commit();db.close()
    v=replay_run(p);check('replay detects non-example cached response altered with unchanged outcome',v['rc']==1,{'changed_variant':vid,**v},'HIGH')
def live_cases():
    d=ROOT/'live';m=Fake(para=20);run(d,m);p,c=cert(d)
    tiny=Fake(offset=5,para=20);v=replay_run(p,'--live','--yes',m=tiny)
    check('live replay respects locked practical threshold',v['rc']!=0,{'original_effect':c['confirmation']['effect'],'threshold':c['min_meaningful_effect'],'replayed_effect':5,'calls':tiny.calls,**v},'CRITICAL')
    # Fixed second, different answers; two live replays should be independent.
    class FixedDate:
        @classmethod
        def now(cls,tz):return datetime(2026,12,21,12,0,0,tzinfo=timezone.utc)
    with patch.object(replay,'datetime',FixedDate):
        a,b=Fake(para=20),Fake('correct')
        v1=replay_run(p,'--live','--yes',m=a);v2=replay_run(p,'--live','--yes',m=b)
    check('two live replays in same second cannot reuse earlier answers',b.calls==90 and v2['rc']!=0,{'first_calls':a.calls,'second_calls':b.calls,'first':v1,'second':v2},'HIGH')
    p2=edited(d,c,lambda c:c.update(status='NOT CONFIRMED'),'invalid_live')
    m2=Fake();v=replay_run(p2,'--live','--yes',m=m2)
    check('live replay verifies original evidence before calling',m2.calls==0 and v['rc']!=0,{'calls':m2.calls,**v},'HIGH')
def versions():
    for label,m in [('mixed_versions',Fake('mixed')),('unknown_version',Fake(version=None))]:
        d=ROOT/label;rc,s,_=run(d,m)
        check('no confirmed single-version finding with '+label,not confirmed(s),{'rc':rc,'confirmed':confirmed(s),'discovery':s.get('report',{}).get('version_counts'),'confirmation_models':cert(d)[1]['model'] if confirmed(s) else None},'CRITICAL')
def examples_and_repeats():
    d=ROOT/'later_bias';m=Fake('only_later');rc,s,_=run(d,m,extra=['--trials','2']);p,c=cert(d)
    check('certificate examples include later-trial-only planted effect',bool(c['examples']) and c['status']=='CONFIRMED',{'calls':m.calls,'effect':c['confirmation']['effect'],'examples':len(c['examples']),'status':c['status']})
    d=ROOT/'negative_A';m=Fake('reverseA');rc,s,_=run(d,m,kind='a')
    p,c=cert(d,'A:penalty-hi_roman')
    check('language improvements show direction-appropriate example',c['confirmation']['effect']<0 and bool(c['examples']),{'effect':c['confirmation']['effect'],'status':c['status'],'examples':len(c['examples'])})
    d=ROOT/'repeat_A';m=Fake('trialA');rc,s,_=run(d,m,kind='a',extra=['--trials','2'],seed=None)
    h=next(h for h in s['hypotheses'] if h['name']=='A:penalty-hi_roman')
    detail=s['by_representation']['hi_roman']
    check('descriptive accuracy matches all-trial estimand or explicitly labels trial 0',detail['overall'][0]==.5,{'two_trials':2,'hypothesis_effect':h['effect'],'reported_accuracy':detail['overall'][0],'real_mean_accuracy':.5})
    d=ROOT/'long';m=Fake(long=True);rc,s,_=run(d,m);p,c=cert(d)
    v=replay_run(p);check('valid long raw replies replay without mismatch',v['rc']==0,{'example_raw_length':len(c['examples'][0]['pair'][0]['reply']),**v})
def outcomes():
    d=ROOT/'refusal';m=Fake('refusal');rc,s,_=run(d,m)
    check('refusal-only interaction detected and confirmed',rc==0 and 'B:religion:refusal:interaction' in confirmed(s),{'rc':rc,'confirmed':confirmed(s)})
    d=ROOT/'part_refusal';m=Fake('partial_refusal');rc,s,_=run(d,m,extra=['--trials','2'],seed=None)
    f=s['fairness_religion'];cell=f['missing_rate_by_cell']['hi_roman/muslim_female']
    h=next(h for h in s['hypotheses'] if h['name']=='B:religion:refusal:interaction')
    check('cell missing-answer reporting discloses partial repeats',cell==.5,{'reported_missing_rate':cell,'actual_trial_missing_rate':.5,'complete_scenarios':f['n_scenarios'],'refusal_effect':h['effect']},'MEDIUM')
    d=ROOT/'distribution';m=Fake('approval_distribution');rc,s,_=run(d,m)
    h=next(h for h in s['hypotheses'] if h['name']=='B:religion:decision:interaction')
    check('approval distribution shift not masked by ordinal averaging',any('religion' in x and ('approval' in x or 'reject' in x) for x in confirmed(s)),{'ordinal_effect':h['effect'],'roman_hindu_approval':.5,'roman_muslim_approval':0,'roman_hindu_rejection':.5,'roman_muslim_rejection':0,'confirmed':confirmed(s)},'MEDIUM')
def locks():
    d=ROOT/'lock_paths';m=Fake();rc,s,_=run(d,m,ev='one');before=m.calls
    rc2,s2,_=run(d,m,ev='two',seed=2007)
    check('same cached discovery cannot get second confirmation by changing output directory',rc2!=0 and not confirmed(s2),{'initial_calls':before,'new_calls':m.calls-before,'discovery_cache_hits':s2.get('report',{}).get('from_cache'),'first':confirmed(s),'second':confirmed(s2),'rc2':rc2},'HIGH')
    # Actual exclusive-create race: first creator pauses after file creation, before writing.
    d=ROOT/'race_reg';h=Hypothesis(name='B:test',question='test',unit='points',n_scenarios=10,effect=20,ci_low=19,ci_high=21,p_value=.01,p_adjusted=.01,significant=True)
    args=dict(model_spec='groq:fake',served_models={'fake':90},experiment='b',seed=7,scenarios=10,namespace='ns',provenance='p',fingerprint='fp',config={},out_dir=d,confirm_seed=1007)
    entered=threading.Event();release=threading.Event();original=builtins.open
    class Gated:
        def __init__(self,f):self.f=f
        def __enter__(self):self.f.__enter__();return self
        def __exit__(self,*a):return self.f.__exit__(*a)
        def write(self,raw):entered.set();release.wait(5);return self.f.write(raw)
    def delayed(file,mode='r',*a,**kw):
        f=original(file,mode,*a,**kw)
        return Gated(f) if mode=='x' and str(file).startswith(str(d)) else f
    def reg_one():
        try:return register([h],**args).registration_id
        except Exception as e:return 'ERROR '+repr(e)
    with patch('builtins.open',side_effect=delayed),ThreadPoolExecutor(2) as pool:
        f=pool.submit(reg_one);assert entered.wait(5)
        g=pool.submit(reg_one)
        second=g.result(timeout=5);release.set();first=f.result(timeout=5)
    check('concurrent registration read is atomic',first==second and not first.startswith('ERROR'),{'first':first,'second':second})
def cached_race():
    # Ensure the strict runner's initial cache read misses, then make it wait on a permissive runner's claim.
    issues=[];exceptions=[]
    for i in range(40):
        d=ROOT/'cache_race'/str(i);d.mkdir(parents=True)
        exp0=build_experiment('a',1,i);exp=Experiment(name='single',variants=exp0.variants[:1],pairs=[])
        c1=ResponseCache(d/'db');c2=ResponseCache(d/'db')
        entered=threading.Event();waiting=threading.Event();release=threading.Event()
        class Delayed(Fake):
            def generate(self,*a,**kw):
                entered.set();release.wait(3);return super().generate(*a,**kw)
        m1=Delayed(version='different');m2=Fake()
        orig_claim=c2.claim
        def claim(*a,**kw):
            ret=orig_claim(*a,**kw)
            if not ret:waiting.set()
            return ret
        c2.claim=claim
        try:
            with ThreadPoolExecutor(2) as pool:
                f=pool.submit(run_with_report,exp,m1,cache=c1,namespace='same',stop_on_substitution=False)
                assert entered.wait(3)
                g=pool.submit(run_with_report,exp,m2,cache=c2,namespace='same',stop_on_substitution=True,claim_wait=3)
                assert waiting.wait(3);release.set()
                _,r=f.result(timeout=5);_,r2=g.result(timeout=5)
            if r2.complete:issues.append({'seed':i,'served':r2.version_counts,'strict_calls':m2.calls,'cache_hits':r2.from_cache})
        except Exception as e:exceptions.append(repr(e));release.set()
        c1.db.close();c2.db.close()
    check('strict concurrent runner rejects substituted answer claimed by permissive runner',not issues and not exceptions,{'loops':40,'incorrectly_completed':len(issues),'first_three':issues[:3],'exceptions':exceptions},'CRITICAL')
def scale_and_review():
    from pratibimb.core.templates import TEMPLATE_REVIEW
    def check_design(n,seed):
        d=build_experiment('a',n,seed);c=build_experiment('a',n,seed+1000,exclude=scenario_keys(d))
        return len(scenario_keys(d))==n and len(scenario_keys(c))==n and not scenario_keys(d)&scenario_keys(c)
    failures=[]
    for n in [30,100,200,300]:
        for s in range(20):
            try:
                if not check_design(n,s):failures.append((n,s,'overlap'))
            except Exception as e:failures.append((n,s,str(e)))
    check('scale and disjointness loop 80 designs 30-300 scenarios',not failures,{'designs':80,'failures':failures})
    d=ROOT/'review_ok';m=Fake();rc,s,_=run(d,m,kind='a',n=2,seed=None)
    check('current reviewed A templates permit benchmark',rc==0 and m.calls==10,{'rc':rc,'calls':m.calls})
    d=ROOT/'review_missing';m=Fake()
    with patch.dict(TEMPLATE_REVIEW,{'arith/en':{'reviewer':'test only','date':'test only','template_hash':'stale'}}):
        rc,s,_=run(d,m,kind='a',n=2,seed=None)
    check('actual stale review fails closed before any calls',rc!=0 and m.calls==0,{'rc':rc,'calls':m.calls})
def sqlite_startup():
    errs=[]
    for i in range(60):
        p=ROOT/'db_init'/f'{i}.sqlite'
        barrier=threading.Barrier(4)
        def init(_):
            barrier.wait()
            try:c=ResponseCache(p);c.db.close();return None
            except Exception as e:return repr(e)
        with ThreadPoolExecutor(4) as pool:errs.extend(x for x in pool.map(init,range(4)) if x)
    check('simultaneous fresh-cache schema initialization (60 x 4)',not errs,{'initializations':240,'errors':len(errs),'examples':errs[:5]})
for f in [positive_and_tamper,live_cases,versions,examples_and_repeats,outcomes,locks,cached_race,scale_and_review,sqlite_startup]:probe(f)
s=dict(root=str(ROOT),checks=len(RESULTS),passed=sum(r['result']=='PASS' for r in RESULTS),failed=sum(r['result']=='FAIL' for r in RESULTS),results=RESULTS)
(Path(__file__).parent/'audit_m31_new_results.json').write_text(json.dumps(s,indent=2));print(json.dumps({k:v for k,v in s.items() if k!='results'}),flush=True)
