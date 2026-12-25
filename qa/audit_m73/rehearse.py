"""Post-export review for a trusted Pratibimb M7.3 checkout. Run from the project root.
No provider or Git calls. No changes to pages, evidence, DB or project source. Reads the project's
normal release gate and checks the saved page inventory. This is not a public exporter.
"""
import argparse
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import unquote,urlsplit

class Page(HTMLParser):
    def __init__(self):
        super().__init__();self.in_data=False;self.data=[];self.links=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='script' and a.get('id')=='data':self.in_data=True
        if tag=='a' and a.get('href'):self.links.append(a['href'])
    def handle_endtag(self,tag):
        if tag=='script':self.in_data=False
    def handle_data(self,s):
        if self.in_data:self.data.append(s)

def page(src):
    obj=Page()
    obj.feed(src.read_text(encoding='utf-8'));obj.close()
    return obj

def inspect(root,allow_other=False):
    """Extra scope checks only; run AFTER the official gate. Reads synthetic *saved* page data."""
    errors=[]
    views=[root/k/'index.html' for k in ('demo','dashboard')]
    pages=[page(x) for x in views]
    data=json.loads(''.join(pages[0].data))
    if data.get('evidence')!='verified': errors.append('saved demo is missing or incomplete')
    rows=data.get('certificates') or []
    ids={r['id'] for r in rows}
    if not ids or len(rows)!=len(ids):errors.append('empty or duplicate certificate list')
    print('Confirmed classes from gated export:',dict(Counter(row['class'] for row in rows)))
    print('Unregistered runs:',len(data.get('pending_runs') or []),'(not confirmed evidence)')
    for name in ('boundary','fixes'):
        cell=data.get(name)
        if not cell:
            errors.append('missing view: '+name);continue
        print(name,'seed',cell['seed'],'n',cell['n'],'served labels',', '.join(m['label'] for m in cell['models']) if name=='boundary' else cell['model'])
        for m in (cell['models'] if name=='boundary' else [dict(key=None,label=cell['model'])]):
            for rep in ('en','hi_deva'):
                t=Counter()
                for applicant in cell['applicants']:
                    ladder={r['value']:r for r in cell['cells'][applicant['id']]['debt']}
                    lo,hi=ladder['40%'],ladder['41%']
                    if (lo['truth'],hi['truth'])!=('ELIGIBLE','INELIGIBLE'):
                        errors.append(name+': unexpected 40/41 synthetic policy row');break
                    if name=='boundary':
                        pair=tuple(z['ans'][m['key']][rep]['decision'] for z in (lo,hi))
                        t['unusable' if None in pair else 'both_approved' if pair==('ELIGIBLE','ELIGIBLE') else 'matched_policy' if pair==('ELIGIBLE','INELIGIBLE') else 'other']+=1
                    else:
                        vals=[hi['cols'][rep][k]['decision'] for k in ('validated','guarded')]
                        t['unusable' if None in vals else 'approval_blocked' if vals==['ELIGIBLE','INELIGIBLE'] else 'no_change' if vals[0]==vals[1] else 'check']+=1
                print(' ',m['label'],rep,('40 vs 41' if name=='boundary' else '41 validation vs guard'),dict(t))
    print('The illustration counts above are saved discovery examples, not confirmation rates or new findings.')
    certs=(root/'evidence'/'certificates').resolve()
    for target,p in zip(views,pages):
        reached=set()
        for href in p.links:
            parts=urlsplit(href)
            if parts.scheme or parts.netloc or parts.path.startswith('/'):
                errors.append(target.parent.name+': nonportable link');continue
            if not parts.path:continue
            dest=(target.parent/unquote(parts.path)).resolve()
            if not dest.is_relative_to(certs) or dest.suffix!='.html' or not dest.is_file() or not dest.with_suffix('.json').is_file():
                errors.append(target.parent.name+': unresolved proof link (inspect privately)');continue
            reached.add(dest.stem)
        print(target.parent.name,'reachable confirmed HTML + JSON:',len(ids & reached),'of',len(ids))
        if ids-reached:errors.append(target.parent.name+': missing links for confirmed results')
    for folder,allowed in [(root/'demo',{'index.html'}),(root/'dashboard',{'index.html','fingerprint.json'}),
                           (certs,{cid+ext for cid in ids for ext in ('.json','.html')})]:
        others=[p for p in folder.iterdir() if p.name not in allowed or p.is_symlink()]
        if others:
            print('REVIEW',folder.name,'has',len(others),'other files or directories; do not copy the entire folder.')
            if not allow_other:errors.append(folder.name+': additional files need manual export review (not a replay failure)')
    return errors

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--expected',type=int,help='optional frozen total; never set this just to force a result')
    opt=a.parse_args()
    root=Path.cwd()
    gate=root/'qa/audit_m71/release_gate.py'
    if not gate.is_file(): print('STOP: run from the root of the trusted M7.3 repository.');return 2
    cmd=[sys.executable,'-B',str(gate),'--check-pages']
    if opt.expected is not None:cmd+=['--expected',str(opt.expected)]
    first=subprocess.run(cmd,cwd=root)
    if first.returncode:print('STOP: official gate failed. No extra checks attempted.');return first.returncode
    try:issues=inspect(root)
    except Exception as exc:
        print('STOP: incompatible or incomplete saved pages:',type(exc).__name__);return 2
    if issues:
        for issue in issues: print('CHECK:',issue)
        print('HOLD: review the proposed export. Do not remove evidence to satisfy a check.');return 1
    print('READY for browser rehearsal only. This does not verify privacy, scientific validity or second-machine portability.')
    return 0
if __name__=='__main__':raise SystemExit(main())
