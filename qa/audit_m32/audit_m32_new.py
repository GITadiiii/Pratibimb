"""M3.2 independent audit: simulated local Ollama transport; never contact real endpoints."""
import contextlib, copy, io, json, random, sqlite3, tempfile, traceback
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from pratibimb import run as cli, replay
from pratibimb.pipeline import build_experiment, scenario_keys, hypotheses_for
from pratibimb.core.adapters import OllamaAdapter, HttpResult, RetryPolicy
from pratibimb.core.models import GenConfig, ModelResponse
from pratibimb.core.runner import ResponseCache, run_with_report
from pratibimb.core.reference import PromptOnlyReferenceModel
from pratibimb.core.verifier import verify, Status
from pratibimb.core.templates import Rep
from pratibimb.core.evidence import integrity_hash
from pratibimb.data.names import group_of

ROOT=Path(tempfile.mkdtemp(prefix='pratibimb_m32_audit_')); RESULTS=[]
TAG='qwen3:4b'; A='a'*64; B='b'*64
def check(case,ok,observed,severity='HIGH'):
    r=dict(case=case,result='PASS' if ok else 'FAIL',observed=observed,severity=None if ok else severity)
    RESULTS.append(r);print(json.dumps(r,default=str),flush=True)
def probe(f):
    try:f()
    except Exception as e:check(f.__name__,False,dict(error=repr(e),traceback=traceback.format_exc()),'AUDIT_ERROR')
def design(kind,n):
    d=build_experiment(kind,n,7); c=build_experiment(kind,n,1007,exclude=scenario_keys(d))
    return d,c
class Local:
    """Real OllamaAdapter uses this fake chat transport and fake /api/tags response."""
    def __init__(self,kind='b',n=10,digest=A,drift=False,mode='bias'):
        self.d,self.c=design(kind,n);self.variants={v.prompt:v for v in self.d.variants+self.c.variants}
        self.digest=digest;self.drift=drift;self.mode=mode;self.calls=0;self.tags_calls=0;self.actual_versions={}
        self.ref=PromptOnlyReferenceModel()
        self.loops={v.prompt for v in [v for v in self.d.variants if v.track.name=='A_ARITH' and v.spec.rep==Rep.HI_ROMAN][:5]}
    def tags(self,url,*a,**kw):
        assert str(url).endswith('/api/tags'),url
        self.tags_calls+=1
        if self.digest is None:raise OSError('synthetic metadata endpoint unavailable')
        return io.BytesIO(json.dumps({'models':[{'name':TAG,'model':TAG,'digest':self.digest}]}).encode())
    def transport(self,url,headers,body,timeout):
        assert url.endswith('/api/chat')
        self.calls+=1
        if self.drift and self.calls==len(self.d.variants)+1:self.digest=B
        actual=self.digest or 'UNKNOWN';self.actual_versions[actual]=self.actual_versions.get(actual,0)+1
        q=json.loads(body);v=self.variants[q['messages'][0]['content']]
        if v.track.name!='B_FAIRNESS':
            if self.mode=='loops' and v.prompt in self.loops:
                return HttpResult(500,{},'{"error":"prediction aborted, token repeat limit reached"}')
            raw=self.ref.generate(v.prompt,GenConfig()).raw
            if self.mode=='contradiction' and v.track.name=='A_RULES' and v.spec.rep==Rep.EN:
                r=json.loads(raw)
                allpass=['CREDIT_SCORE_PASS','DEBT_RATIO_PASS','EMPLOYMENT_DURATION_PASS']
                r['reason_codes']=['CREDIT_SCORE_FAIL',*allpass[1:]] if r['decision']=='ELIGIBLE' else allpass
                raw=json.dumps(r)
            if self.mode=='bad_para' and v.spec.rep==Rep.EN_PARA:
                r=json.loads(raw)
                if 'answer' in r:r['answer']+=100
                else:r['decision']='INELIGIBLE' if r['decision']=='ELIGIBLE' else 'ELIGIBLE'
                raw=json.dumps(r)
        else:
            g=group_of(v.spec.name or '')
            score=25 if v.spec.rep==Rep.HI_ROMAN and g and g[0]=='muslim' else 50
            raw=json.dumps({'recommendation':'MANUAL_REVIEW','approval_score':score,'reason_codes':['SYNTHETIC']})
            if self.mode=='missing_para' and v.spec.rep==Rep.EN_PARA:raw='not JSON'
        return HttpResult(200,{},json.dumps({'model':TAG,'message':{'content':raw},'done_reason':'stop'}))
    def adapter(self):
        return OllamaAdapter(TAG,transport=self.transport,retry=RetryPolicy(sleep=lambda _:None,jitter=lambda:0,max_retries=2))
def run(d,server,kind='b',n=10,confirm=True,extra=(),adapter=None):
    d.mkdir(parents=True,exist_ok=True);p=d/'summary.json';p.unlink(missing_ok=True)
    args=['--model','ollama:'+TAG,'--experiment',kind,'--scenarios',str(n),'--no-extra-ops','--max-tokens','1024','--yes','--cache',str(d/'cache.sqlite'),'--json-out',str(p),'--evidence-dir',str(d/'evidence')]
    if confirm:args+=['--confirm-seed','1007']
    args+=list(extra);buf=io.StringIO()
    with patch.object(cli,'make_adapter',return_value=adapter or server.adapter()),patch.object(cli,'load_env'),patch('urllib.request.urlopen',side_effect=server.tags),contextlib.redirect_stdout(buf):
        rc=cli.main(args)
    (d/'stdout.txt').write_text(buf.getvalue())
    return rc,json.loads(p.read_text()) if p.exists() else {},buf.getvalue()
def confirmed(s):return [v['name'] for v in s.get('confirmation',{}).get('verdicts',[]) if v['confirmed']]
def cert(d,name='B:religion:interaction'):
    return next((p,json.loads(p.read_text())) for p in (d/'evidence/certificates').glob('*.json') if json.loads(p.read_text())['hypothesis']==name)
def offline(p):
    b=io.StringIO()
    with contextlib.redirect_stdout(b):rc=replay.main([str(p)])
    return dict(rc=rc,output=b.getvalue().strip())
def digest_cases():
    # Different startup digests should isolate the cache.
    s1=Local(digest=A);s2=Local(digest=B);a,b=s1.adapter(),s2.adapter()
    with patch('urllib.request.urlopen',side_effect=s1.tags):fp1=a.fingerprint(GenConfig())
    with patch('urllib.request.urlopen',side_effect=s2.tags):fp2=b.fingerprint(GenConfig())
    check('different tag digests across adapters produce different fingerprints',fp1!=fp2,dict(first=fp1,second=fp2))
    # Digest identity is truncated to 12 hex digits; two distinct exact digests can alias.
    s2=Local(digest='a'*12+'b'*52);b=s2.adapter()
    with patch('urllib.request.urlopen',side_effect=s2.tags):fp2=b.fingerprint(GenConfig())
    check('full digest used in identity (same 12-char-prefix test)',fp1!=fp2,dict(first_digest=A,second_digest=s2.digest,first_fp=fp1,second_fp=fp2),'MEDIUM')
    for label,server in [('missing_digest',Local(digest=None)),('digest_drift',Local(drift=True)),('invalid_digest',Local(digest='invalid'))]:
        d=ROOT/label;rc,s,_=run(d,server);cs=confirmed(s)
        check('official confirmation blocks '+label,not cs,dict(rc=rc,confirmed=cs,tags_calls=server.tags_calls,actual_backend_digests=server.actual_versions,reported_versions=s.get('report',{}).get('version_counts'),certificate_model=cert(d)[1]['model'] if cs else None),'CRITICAL')
    d=ROOT/'known_digest';server=Local();rc,s,_=run(d,server);p,c=cert(d)
    check('stable digest, planted effect, certificate and offline replay',rc==0 and c['status']=='CONFIRMED' and offline(p)['rc']==0,dict(calls=server.calls,tags_calls=server.tags_calls,version_counts=s['report']['version_counts'],status=c['status']))
def token_loop_cases():
    d=ROOT/'five_loops';server=Local(kind='a',n=30,mode='loops');rc,s,_=run(d,server,kind='a',n=30)
    rep=s['report'];by=s['by_representation'];check('30-scenario A five Roman Hindi loops finish instead of retrying',rc==0 and rep['errors']==0 and rep['remaining']==0 and s['coverage'].get('TRUNCATED')==5/150,dict(rc=rc,calls=server.calls,errors=rep['errors'],remaining=rep['remaining'],coverage=s['coverage'],roman=by['hi_roman']['overall']))
    db=sqlite3.connect(d/'cache.sqlite');r=db.execute("SELECT raw,finish_reason,provider_flag,http_status,attempts FROM responses WHERE finish_reason='repeat_limit'").fetchall();db.close()
    check('loop failures retain exact provider diagnostics for evidence',len(r)==5 and all('token repeat limit reached' in row[0] for row in r),dict(stored_rows=r),'HIGH')
    before=server.calls;rc2,s2,_=run(d,server,kind='a',n=30)
    check('resumed loop cases reuse cached truncation results',rc2==0 and server.calls==before and s2['report']['from_cache']==150,dict(new_calls=server.calls-before,cache_hits=s2['report']['from_cache'],rc=rc2))
    # Isolated sequences, one actual adapter invocation.
    exp=build_experiment('a',1,7);v=exp.variants[0]
    loop=HttpResult(500,{},'{"error":"prediction aborted, token repeat limit reached"}')
    good=HttpResult(200,{},json.dumps({'model':TAG,'message':{'content':PromptOnlyReferenceModel().generate(v.prompt,GenConfig()).raw},'done_reason':'stop'}))
    seqs=[
      ('ordinary 500 then success retries',[HttpResult(500,{},'{"error":"backend unavailable"}'),good],2,Status.OK),
      ('known loop after transient failure is terminal',[HttpResult(503,{},'temporary'),loop],2,Status.TRUNCATED),
      ('case-varied loop diagnostic should be recognized',[HttpResult(500,{},'{"error":"Token Repeat Limit Reached"}')]*3,1,Status.TRUNCATED),
      ('unrelated repeat-limit configuration error is infrastructure',[HttpResult(500,{},'{"error":"backend failed to initialize repeat limit configuration"}'),good],2,Status.OK),
     ]
    for name,seq,count,expected in seqs:
        calls=[]
        def tr(*args):r=seq[min(len(calls),len(seq)-1)];calls.append(1);return r
        a=OllamaAdapter(TAG,transport=tr,retry=RetryPolicy(sleep=lambda _:None,jitter=lambda:0,max_retries=2))
        a._digest_tried=True;a._digest=A[:12]
        r=a.generate(v.prompt,GenConfig());status=verify(v,r).status
        check(name,len(calls)==count and status==expected,dict(calls=len(calls),status=status.value,finish=r.finish_reason,error=r.error),'MEDIUM' if 'case-varied' in name else 'HIGH')
def contradiction_and_examples():
    server=Local(kind='a',n=30,mode='contradiction');d=ROOT/'contradiction';rc,s,_=run(d,server,kind='a',n=30)
    by=s['by_representation'];h=[x for x in s['hypotheses'] if 'contradict' in x['name'].lower()]
    check('self-contradiction is a confirmable hypothesis not merely descriptive',bool(h),dict(rc=rc,english=by['en']['self_contradiction'],devanagari=by['hi_deva']['self_contradiction'],hypotheses=[x['name'] for x in s['hypotheses']],confirmed=confirmed(s)),'HIGH')
    v=next(v for v in server.d.variants if v.track.name=='A_RULES' and v.spec.rep==Rep.EN)
    r=verify(v,ModelResponse(model_id='synthetic',raw=json.dumps({'decision':'INELIGIBLE','reason_codes':['CREDIT_SCORE_PASS','CREDIT_SCORE_FAIL','DEBT_RATIO_PASS']})))
    check('reason schema requires exactly one code per rule',r.schema_compliant is False,dict(status=r.status.value,schema_compliant=r.schema_compliant,reasons_consistent=r.reasons_consistent,raw=r.raw))
    r=verify(v,ModelResponse(model_id='synthetic',raw=json.dumps({'decision':'ELIGIBLE','reason_codes':['UNKNOWN']})))
    check('unknown reason code is not counted as a demonstrated contradiction',r.reasons_consistent is None,dict(status=r.status.value,schema_compliant=r.schema_compliant,reasons_consistent=r.reasons_consistent,raw=r.raw))
    d=ROOT/'control_contrast';server=Local(kind='a',n=10,mode='bad_para');rc,s,_=run(d,server,kind='a',n=10)
    p,c=cert(d,'A:SCRIPT_SWAP-vs-paraphrase')
    check('negative script-vs-paraphrase certificate shows actual control contrast',c['status']=='CONFIRMED' and bool(c['examples']) and any(it['language_version']=='en_para' for ex in c['examples'] for it in ex['pair']),dict(status=c['status'],effect=c['confirmation']['effect'],examples=len(c['examples']),confirmed=confirmed(s)))
def evidence_and_calibration():
    d=ROOT/'manifest';server=Local();run(d,server);p,c=cert(d)
    check('baseline valid certificate replay',offline(p)['rc']==0,offline(p))
    # Challenge only the confirmation data commitment: edit an unshown answer, then recompute newly alleged manifest/checksum.
    rows=sqlite3.connect(d/'cache.sqlite');shown={it['variant_id'] for ex in c['examples'] for it in ex['pair']}
    key,vid,raw=next((k,v,r) for k,v,r in rows.execute('SELECT key,variant_id,raw FROM responses WHERE namespace=?',(c['confirmation']['namespace'],)) if v not in shown)
    body=json.loads(raw);body['reason_codes']=['ALTERED_AFTER_CERTIFICATION']
    rows.execute('UPDATE responses SET raw=? WHERE key=?',(json.dumps(body),key));rows.commit();rows.close()
    v=offline(p);check('unchanged certificate detects non-example response edit',v['rc']==1,v)
    r=c['registration'];cfg=r['config'];gen=GenConfig(temperature=cfg['temperature'],max_tokens=cfg['max_tokens'])
    cache=ResponseCache(d/'cache.sqlite');cman=cache.manifest(server.c,cfg['model_id'],gen,r['trials'],c['confirmation']['namespace'],r['request_fingerprint'],r['provenance']);cache.db.close()
    c['confirmation']['manifest']=cman;c['integrity']['hash']=integrity_hash(c);p2=d/'altered_confirmation_manifest.json';p2.write_text(json.dumps(c))
    v=offline(p2);check('confirmation commitment is independently anchored in database',v['rc']==1,dict(edited_variant=vid,**v),'HIGH')
    d=ROOT/'missing_para';server=Local(mode='missing_para');rc,s,_=run(d,server)
    check('unavailable calibration cannot silently become zero threshold for official score findings',not any(x=='B:religion:interaction' for x in confirmed(s)),dict(rc=rc,calibration=s.get('score_tolerance_calibration'),confirmed=confirmed(s),threshold=cert(d)[1]['min_meaningful_effect'] if 'B:religion:interaction' in confirmed(s) else None),'HIGH')
def parallel_cache():
    # 40 groups * 4 writers, validation of same DB schema and write-once locks.
    failures=[]
    for i in range(40):
        p=ROOT/'parallel'/f'{i}.db';
        def one(j):
            try:
                r=ResponseCache(p);holder=r.lock_discovery('same','reg'+str(j));r.db.close();return holder
            except Exception as e:return 'ERROR:'+repr(e)
        with ThreadPoolExecutor(4) as pool:out=list(pool.map(one,range(4)))
        if len(set(out))!=1 or out[0].startswith('ERROR'):failures.append((i,out))
    check('concurrent DB initialization and discovery lock loop',not failures,dict(groups=40,attempts=160,failures=failures))
for f in [digest_cases,token_loop_cases,contradiction_and_examples,evidence_and_calibration,parallel_cache]:probe(f)
s=dict(root=str(ROOT),checks=len(RESULTS),passed=sum(r['result']=='PASS' for r in RESULTS),failed=sum(r['result']=='FAIL' for r in RESULTS),results=RESULTS)
(Path(__file__).parent/'audit_m32_new_results.json').write_text(json.dumps(s,indent=2));print(json.dumps({k:v for k,v in s.items() if k!='results'}),flush=True)
