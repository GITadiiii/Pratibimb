from helpers import *
from pathlib import Path
root=Path(__file__).parent/'legacy'
for kind,mode in [('a','contradiction'),('b','paraphrase')]:
    d=root/kind; m=Server(kind,16,21,2021,mode);rc,s=run(d,m,kind,16)
    print(kind,rc,m.chat_calls,[(str(p),c['status'],'rules_version' in c) for p,c in certs(d)],flush=True)
