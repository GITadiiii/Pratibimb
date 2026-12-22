from helpers import *
from pathlib import Path
root=Path(__file__).parent/'resume_artifacts'
class InterruptServer(Server):
    def transport(self,*args):
        if self.chat_calls==75:raise KeyboardInterrupt('simulated laptop shutdown after 15 held-out answers')
        return super().transport(*args)
m=InterruptServer('r',12,31,3031,'contradiction');d=root/'R12'
try:
    run(d,m,'r',12,31,3031)
    raise AssertionError('expected interruption')
except KeyboardInterrupt:pass
con=sqlite3.connect(d/'cache.sqlite');before=con.execute('select namespace,count(*) from responses group by namespace').fetchall();con.close()
m2=Server('r',12,31,3031,'contradiction');rc,s=run(d,m2,'r',12,31,3031)
c=certs(d); replays=[replay_offline(p)[0] for p,_ in c]
obs=dict(saved_before_interrupt=before,chat_after_resume=m2.chat_calls,rc=rc,confirmed=confirmed(s),replays=replays)
print(json.dumps(obs),flush=True)
assert rc==0 and m2.chat_calls==45 and len(c)>0 and all(x==0 for x in replays)
