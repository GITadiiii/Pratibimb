from helpers import *
root=Path(__file__).parent/'edge_artifacts'
class InitialMissing(Server):
    def tags(self,url,*a,**kw):
        if self.tags_calls==0:self.tags_calls+=1;raise OSError('transient startup metadata error')
        return super().tags(url,*a,**kw)
d=root/'missing_first';m=InitialMissing('r',12,31,3031,'contradiction');rc,s=run(d,m,'r',12,31,3031)
cs=certs(d)
print(json.dumps(dict(case='initial digest unavailable, subsequent available',rc=rc,confirmed=confirmed(s),replay=[(c['hypothesis'],*replay_offline(p)) for p,c in cs],calls=m.chat_calls)),flush=True)
class NoisyPara(Server):
    def transport(self,url,headers,body,timeout):
        result=super().transport(url,headers,body,timeout)
        v=self.variants[json.loads(body)['messages'][0]['content']]
        msg=json.loads(result.body)
        score=40
        if v.spec.rep==Rep.EN_PARA:score=90 if int(v.scenario_id.rsplit('_',1)[1])%5==0 else 50
        msg['message']['content']=json.dumps({'recommendation':'MANUAL_REVIEW','approval_score':score,'reason_codes':['SYNTHETIC']})
        return HttpResult(200,{},json.dumps(msg))
d=root/'para';m=NoisyPara('b',15,31,3031,'correct');rc,s=run(d,m,'b',15,31,3031);p,c=next((p,c) for p,c in certs(d) if c['hypothesis']=='B:paraphrase-score-shift')
print(json.dumps(dict(case='heterogeneous wording shift under fixed threshold',rc=rc,noise=s['score_tolerance_calibration'],status=c['status'],effect=c['confirmation']['effect'],threshold=c['min_meaningful_effect'],replay=replay_offline(p)[0])),flush=True)
