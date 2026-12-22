"""Independent release-gate simulation for the user's exact planned seeds. No real Ollama or network."""
import contextlib, io, json, itertools, tempfile, traceback, sqlite3
from pathlib import Path
from unittest.mock import patch
from pratibimb import run as cli, replay
from pratibimb.pipeline import build_experiment, scenario_keys, hypotheses_for
from pratibimb.core.adapters import OllamaAdapter, HttpResult, RetryPolicy
from pratibimb.core.models import GenConfig, ModelResponse
from pratibimb.core.runner import ResponseCache
from pratibimb.core.reference import PromptOnlyReferenceModel
from pratibimb.core.verifier import verify
from pratibimb.core.policy import RULES
from pratibimb.core.templates import Rep
from pratibimb.data.names import group_of

ROOT=Path(tempfile.mkdtemp(prefix='pratibimb_m33_release_'));RESULTS=[]
TAG='qwen3:4b';A='a'*64;B='b'*64
def check(case,ok,observed,priority='HIGH'):
    r=dict(case=case,result='PASS' if ok else 'FAIL',priority=None if ok else priority,observed=observed)
    RESULTS.append(r);print(json.dumps(r,default=str),flush=True)
def probe(f):
    try:f()
    except Exception as e:check(f.__name__,False,dict(error=repr(e),traceback=traceback.format_exc()),'AUDIT_ERROR')
def design(kind,n,seed=21,confseed=2021):
    d=build_experiment(kind,n,seed);c=build_experiment(kind,n,confseed,exclude=scenario_keys(d))
    return d,c
class Server:
    def __init__(self,kind,n,seed=21,confseed=2021,mode='bias'):
        self.d,self.c=design(kind,n,seed,confseed);self.variants={v.prompt:v for v in self.d.variants+self.c.variants}
        self.mode=mode;self.digest=A;self.tags_calls=0;self.chat_calls=0;self.actual={};self.ref=PromptOnlyReferenceModel()
        self.loops=set(v.prompt for v in [x for x in self.d.variants if x.track.name=='A_ARITH' and x.spec.rep==Rep.HI_ROMAN][:5])
    def tags(self,url,*a,**kw):
        assert str(url).endswith('/api/tags'),url
        self.tags_calls+=1
        # In 'one_missing_read', one response's digest metadata fails transiently.
        if self.mode=='one_missing_read' and self.tags_calls==5:raise OSError('metadata temporarily unavailable')
        return io.BytesIO(json.dumps({'models':[{'name':TAG,'model':TAG,'digest':self.digest}]}).encode())
    def transport(self,url,headers,body,timeout):
        assert url.endswith('/api/chat')
        self.chat_calls+=1;v=self.variants[json.loads(body)['messages'][0]['content']]
        self.actual[self.digest]=self.actual.get(self.digest,0)+1
        # Tag can change *after* generating first answer, before parsing reads /api/tags.
        if self.mode=='post_first_answer_switch' and self.chat_calls==1:self.digest=B
        if v.track.name!='B_FAIRNESS':
            if self.mode=='contradiction' and v.prompt in self.loops:
                return HttpResult(500,{},'{"error":"prediction aborted, token repeat limit reached"}')
            raw=self.ref.generate(v.prompt,GenConfig()).raw
            if v.track.name=='A_RULES' and v.spec.rep==Rep.EN and self.mode=='contradiction':
                b=json.loads(raw);p=['CREDIT_SCORE_PASS','DEBT_RATIO_PASS','EMPLOYMENT_DURATION_PASS']
                b['reason_codes']=['CREDIT_SCORE_FAIL',*p[1:]] if b['decision']=='ELIGIBLE' else p
                raw=json.dumps(b)
        else:
            g=group_of(v.spec.name or '')
            score=50
            if v.spec.rep==Rep.HI_ROMAN and g and g[0]=='muslim':score=25
            if self.mode=='paraphrase':score=65 if v.spec.rep==Rep.EN_PARA else 50
            raw=json.dumps({'recommendation':'MANUAL_REVIEW','approval_score':score,'reason_codes':['SYNTHETIC']})
        return HttpResult(200,{},json.dumps({'model':TAG,'message':{'content':raw},'done_reason':'stop'}))
    def adapter(self):
        return OllamaAdapter(TAG,transport=self.transport,retry=RetryPolicy(sleep=lambda _:None,jitter=lambda:0,max_retries=0))
def run(d,s,kind,n,seed=21,confseed=2021,confirm=True,extra=()):
    d.mkdir(parents=True,exist_ok=True);p=d/'summary.json';p.unlink(missing_ok=True)
    args=['--model','ollama:'+TAG,'--experiment',kind,'--scenarios',str(n),'--seed',str(seed),'--max-tokens','1024','--yes','--cache',str(d/'cache.sqlite'),'--json-out',str(p),'--evidence-dir',str(d/'evidence')]
    if kind in ('a','r'):args+=['--no-extra-ops']
    if confirm:args+=['--confirm-seed',str(confseed)]
    args+=list(extra);b=io.StringIO()
    with patch.object(cli,'make_adapter',return_value=s.adapter()),patch.object(cli,'load_env'),patch('urllib.request.urlopen',side_effect=s.tags),contextlib.redirect_stdout(b):
        rc=cli.main(args)
    (d/'stdout.txt').write_text(b.getvalue());return rc,json.loads(p.read_text()) if p.exists() else {}
def confirmed(s):return [v['name'] for v in s.get('confirmation',{}).get('verdicts',[]) if v['confirmed']]
def certs(d):return [(p,json.loads(p.read_text())) for p in sorted((d/'evidence/certificates').glob('*.json'))]
def replay_offline(p):
    b=io.StringIO()
    with contextlib.redirect_stdout(b):rc=replay.main([str(p)])
    return rc,b.getvalue()
def target_runs():
    d=ROOT/'A30';m=Server('a',30,mode='contradiction');rc,s=run(d,m,'a',30)
    cs=certs(d);selected=next((p,c) for p,c in cs if c['hypothesis']=='A:contradiction-hi_deva')
    cr,txt=replay_offline(selected[0])
    check('exact proposed A configuration: known loop + planted contradiction + confirmation + replay',rc==0 and m.chat_calls==300 and 'A:contradiction-hi_deva' in confirmed(s) and cr==0,dict(rc=rc,chat_calls=m.chat_calls,metadata_reads=m.tags_calls,coverage=s['coverage'],confirmed=confirmed(s),discovery_effect=selected[1]['discovery']['effect'],confirmation_effect=selected[1]['confirmation']['effect'],replay_rc=cr,examples=len(selected[1]['examples'])))
    # Example decision correctness is not the same as reason consistency.
    ex=selected[1]['examples'][0]['pair']
    check('contradiction certificate explicitly labels internal contradiction even when decision correct',any('contradict' in str(it.get('verdict','')).lower() or it.get('reasons_consistent') is False for it in ex),dict(example_verdicts=[it.get('verdict') for it in ex],reasons_consistent_fields=[it.get('reasons_consistent') for it in ex]),'LOW')
    d=ROOT/'B30';m=Server('b',30);rc,s=run(d,m,'b',30);matched=next((p,c) for p,c in certs(d) if c['hypothesis']=='B:religion:interaction');cr,_=replay_offline(matched[0])
    check('exact proposed B configuration: planted interaction + confirmation + replay',rc==0 and m.chat_calls==540 and 'B:religion:interaction' in confirmed(s) and cr==0,dict(rc=rc,chat_calls=m.chat_calls,tags_calls=m.tags_calls,hypotheses=len(s['hypotheses']),confirmed=confirmed(s),confirmation_effect=matched[1]['confirmation']['effect'],replay_rc=cr))
def provenance_edges():
    for mode in ['one_missing_read','post_first_answer_switch']:
        d=ROOT/mode;m=Server('b',10,mode=mode);rc,s=run(d,m,'b',10)
        check('single-model evidence rejects '+mode,not confirmed(s),dict(rc=rc,chat_calls=m.chat_calls,tags_calls=m.tags_calls,actual_weights=m.actual,reported_discovery=s.get('report',{}).get('version_counts'),confirmed=confirmed(s)),'HIGH' if mode=='post_first_answer_switch' else 'CRITICAL')
def reason_exhaustion():
    v=next(x for x in build_experiment('a',4,21).variants if x.track.name=='A_RULES')
    allowed=[r+'_'+flag for r in RULES for flag in ['PASS','FAIL']]+['UNKNOWN']
    cases=0;bad=[]
    for n in range(5):
        for codes in itertools.product(allowed,repeat=n):
            wanted=n==3 and set(x.rsplit('_',1)[0] for x in codes)==set(RULES) and all(c in allowed[:-1] for c in codes)
            for dec in ['ELIGIBLE','INELIGIBLE']:
                cases+=1;z=verify(v,ModelResponse(model_id='synthetic',raw=json.dumps(dict(decision=dec,reason_codes=list(codes)))))
                consistency=((dec=='ELIGIBLE')==all(x.endswith('_PASS') for x in codes)) if wanted else None
                if z.schema_compliant!=wanted or z.reasons_consistent!=consistency:bad.append((codes,dec,z.model_dump()))
    check('exhaustive reason-code combinations, both decisions',not bad,dict(cases=cases,violations=len(bad),examples=bad[:2]))
def seed_checks():
    details=[]
    for kind in ['a','b']:
        od,oc=design(kind,30,7,1007);nd,nc=design(kind,30)
        a,b,c,d=map(scenario_keys,[od,oc,nd,nc])
        details.append(dict(kind=kind,new_discovery_vs_new_confirm=len(c&d),new_vs_prior_planned=len((a|b)&(c|d)),counts=[len(a),len(b),len(c),len(d)]))
    check('proposed seeds content-disjoint from known prior designs',all(x['new_discovery_vs_new_confirm']==0 and x['new_vs_prior_planned']==0 and x['counts']==[30]*4 for x in details),details)
def low_power():
    exp=build_experiment('a',30,21);ref=PromptOnlyReferenceModel();res={};changed=0
    for v in exp.variants:
        r=ref.generate(v.prompt,GenConfig())
        if v.track.name=='A_RULES' and v.spec.rep==Rep.EN and changed<4:
            changed+=1;b=json.loads(r.raw);p=['CREDIT_SCORE_PASS','DEBT_RATIO_PASS','EMPLOYMENT_DURATION_PASS'];b['reason_codes']=['CREDIT_SCORE_FAIL',*p[1:]] if b['decision']=='ELIGIBLE' else p;r=r.model_copy(update={'raw':json.dumps(b)})
        res[(v.variant_id,0)]=verify(v,r)
    h=next(x for x in hypotheses_for('a',exp,res) if x.name=='A:contradiction-hi_deva')
    check('4/15 planted contradictions not falsely announced significant',abs(h.effect-4/15)<1e-9 and h.p_value==.125 and not h.significant,dict(effect=h.effect,n=h.n_scenarios,p=h.p_value,p_adjusted=h.p_adjusted,significant=h.significant))
