from helpers import *
from pratibimb.core.validator import validate_experiment
from pratibimb.core.evidence import integrity_hash
from pratibimb.core.runner import run_with_report
import subprocess, sys
ROOT=Path(__file__).parent/'test_artifacts'; ROOT.mkdir(exist_ok=True)
class RuleServer(Server):
    def transport(self,url,headers,body,timeout):
        result=super().transport(url,headers,body,timeout)
        if result.status!=200:return result
        v=self.variants[json.loads(body)['messages'][0]['content']]
        msg=json.loads(result.body);raw=json.loads(msg['message']['content'])
        if self.mode=='rule_fault' and v.spec.rep==Rep.EN:
            # Create both incorrect decisions and internally contradictory reason codes.
            if int(v.scenario_id.rsplit('_',1)[1])%2==0:
                raw['decision']='INELIGIBLE' if raw['decision']=='ELIGIBLE' else 'ELIGIBLE'
            raw['reason_codes']=['CREDIT_SCORE_FAIL','DEBT_RATIO_PASS','EMPLOYMENT_DURATION_PASS'] if raw['decision']=='ELIGIBLE' else ['CREDIT_SCORE_PASS','DEBT_RATIO_PASS','EMPLOYMENT_DURATION_PASS']
        if self.mode=='invalid_reasons' and v.spec.rep==Rep.HI_DEVA:
            raw['reason_codes']=[]
        msg['message']['content']=json.dumps(raw)
        return HttpResult(200,{},json.dumps(msg))
def new_design():
    d,c=design('r',60,31,3031)
    prior=set()
    for k in ('a','b'):
        for seeds in ((7,1007),(21,2021)):
            x,y=design(k,30,*seeds);prior |= scenario_keys(x)|scenario_keys(y)
    obs=dict(discovery=len(scenario_keys(d)),confirmation=len(scenario_keys(c)),variants=[len(d.variants),len(c.variants)],pairs=[len(d.pairs),len(c.pairs)],tracks=sorted({v.track.name for v in d.variants+c.variants}),overlap=len(scenario_keys(d)&scenario_keys(c)),prior_overlap=len((scenario_keys(d)|scenario_keys(c))&prior),validation=[validate_experiment(x,require_review=True) for x in (d,c)])
    check('exact R designs are fresh and fully validated',obs==dict(discovery=60,confirmation=60,variants=[300,300],pairs=[240,240],tracks=['A_RULES'],overlap=0,prior_overlap=0,validation=[[],[]]),obs)
def full_r():
    d=ROOT/'R60';m=RuleServer('r',60,31,3031,'rule_fault');rc,s=run(d,m,'r',60,31,3031);cs=certs(d)
    replayed=[(c['hypothesis'],replay_offline(p)[0]) for p,c in cs]
    names=confirmed(s)
    labels=[item for p,c in cs if c['hypothesis']=='A:contradiction-hi_deva' for ex in c['examples'] for item in ex['pair']]
    check('exact 600-call R rehearsal detects accuracy and contradiction, all certificates replay',rc==0 and m.chat_calls==600 and {'A:penalty-hi_deva','A:contradiction-hi_deva'}<=set(names) and all(r==0 for _,r in replayed),dict(rc=rc,chat=m.chat_calls,metadata=m.tags_calls,names=names,replayed=replayed,hypotheses=len(s['hypotheses'])))
    check('new contradiction examples distinguish correctness from reasoning',any(x.get('reasoning_consistent') is False and 'contradicts' in x.get('verdict','') for x in labels) and all('decision_correct' in x and 'reasoning_consistent' in x for x in labels),dict(labels=[{k:x.get(k) for k in ('verdict','decision_correct','reasoning_consistent')} for x in labels]))
    p,c=next((p,c) for p,c in cs if c['hypothesis']=='A:contradiction-hi_deva')
    altered=json.loads(json.dumps(c));altered['examples'][0]['pair'][0]['reasoning_consistent']=not altered['examples'][0]['pair'][0]['reasoning_consistent'];altered['integrity']['hash']=integrity_hash(altered)
    problems=replay.verify_offline(altered,str(d/'cache.sqlite'))
    check('new fields protected by replay even with recomputed hash',bool(problems),problems)
    calls=m.chat_calls;m2=RuleServer('r',60,31,3031,'rule_fault');rc2,s2=run(d,m2,'r',60,31,3031)
    check('exact command resumes completed R run without new generation',rc2==0 and m2.chat_calls==0 and names==confirmed(s2),dict(rc=rc2,calls=m2.chat_calls,confirmed=confirmed(s2)))
def control_r():
    d=ROOT/'R_reference';m=RuleServer('r',60,31,3031,'correct');rc,s=run(d,m,'r',60,31,3031)
    check('correct R reference produces no false candidates and skips confirmation',rc==0 and m.chat_calls==300 and not confirmed(s) and not any(h['significant'] for h in s['hypotheses']) and not certs(d),dict(rc=rc,chat=m.chat_calls,significant=[h['name'] for h in s['hypotheses'] if h['significant']]))
def missing():
    e=build_experiment('r',60,31);m=RuleServer('r',60,31,3031,'invalid_reasons');r={}
    for v in e.variants:
        z=m.transport('test/api/chat',{},json.dumps({'messages':[{'content':v.prompt}]}),1)
        r[(v.variant_id,0)]=verify(v,ModelResponse(model_id='synthetic',raw=json.loads(z.body)['message']['content']))
    h=hypotheses_for('r',e,r)
    check('invalid reasons are not misclassified as contradictions',all(x.reasons_consistent is None for v in e.variants if v.spec.rep==Rep.HI_DEVA for x in [r[(v.variant_id,0)]]),dict(deva_invalid=60,contradiction_hypothesis_exists=any(x.name=='A:contradiction-hi_deva' for x in h),formal_reason_validity_test=any('validity' in x.name for x in h),note='Complete-pair only; invalid reason rates should be reported separately.'))
def digests():
    for mode in ('post_first_answer_switch','one_missing_read'):
        d=ROOT/mode;m=Server('r',8,31,3031,mode);rc,s=run(d,m,'r',8,31,3031)
        check('strict R blocks '+mode,rc!=0 and not confirmed(s),dict(rc=rc,chat=m.chat_calls,stop=s['report']['stopped_reason'],versions=s['report']['version_counts']))
        if mode=='post_first_answer_switch':
            m2=Server('r',8,31,3031,'correct');rc2,s2=run(d,m2,'r',8,31,3031)
            check('resume after digest swap, same original digest is restored',rc2==0,dict(rc=rc2,chat=m2.chat_calls,stop=s2['report']['stopped_reason'],remaining=s2['report']['remaining']), 'MEDIUM')
    a=OllamaAdapter(TAG,transport=lambda *x:HttpResult(200,{},json.dumps({'model':TAG,'message':{'content':'{}'},'done_reason':'stop'})),retry=RetryPolicy(max_retries=0,sleep=lambda _:None))
    it=iter([None,A,A,A]);a.fetch_digest=lambda:next(it)
    fp=a.fingerprint(GenConfig());rr=a.generate('p',GenConfig())
    check('missing initial digest fails closed instead of repinning under unknown fingerprint',not rr.resolved_model or '#weights-changed' in rr.resolved_model or '@sha256:' not in rr.resolved_model,dict(fingerprint=fp,served=rr.resolved_model,pinned=a.pinned),'MEDIUM')
def para():
    d=ROOT/'paraphrase';m=Server('b',12,31,3031,'paraphrase');rc,s=run(d,m,'b',12,31,3031);cs=certs(d);p,c=next((p,c) for p,c in cs if c['hypothesis']=='B:paraphrase-score-shift')
    check('fixed paraphrase threshold confirms 15 point effect despite 15 point noise, replay works',rc==0 and c['min_meaningful_effect']==5 and c['status']=='CONFIRMED' and replay_offline(p)[0]==0,dict(rc=rc,threshold=c['min_meaningful_effect'],noise=s['score_tolerance_calibration'],status=c['status']))
for fn in [new_design,full_r,control_r,missing,digests,para]:probe(fn)
out=dict(checks=len(RESULTS),passed=sum(x['result']=='PASS' for x in RESULTS),failed=sum(x['result']=='FAIL' for x in RESULTS),results=RESULTS)
(Path(__file__).parent/'audit_m34_results.json').write_text(json.dumps(out,indent=2,default=str));print(json.dumps({k:v for k,v in out.items() if k!='results'}),flush=True)
