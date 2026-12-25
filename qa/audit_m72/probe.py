"""Read-only with respect to a real repo: works on disposable mock runs, not your evidence."""
from pathlib import Path
import contextlib,json,sys,tempfile,sqlite3,os,shutil
from unittest.mock import patch
root=Path.cwd()
sys.path[:0]=[str(root),str(root/'qa'/'audit_m71')]
from test_pratibimb_audit import EnglishIgnoresCredit, _reviewed, _run
from release_gate import check_release
from pratibimb import live, demo, fingerprint as fp
from pratibimb.core.evidence import Registration,registration_id_of
from collections import Counter
def check(label,ok,actual=''):
    print('OK' if ok else 'REVIEW',label,actual,flush=True)
    cnt['pass' if ok else 'flag']+=1
cnt=Counter()
def stage(p):
    os.chdir(p)
    _reviewed.__wrapped__()
    for kind in ('d','m-checklist+validate'):
        m=EnglishIgnoresCredit()
        if kind=='d':
            m.generate=lambda *a,**kw: m.ref.generate(*a,**kw).model_copy(update={'model_id':m.model_id,'resolved_model':'fake'})
        else:
            original=m.generate
            m.generate=lambda *a,**kw: original(*a,**kw).model_copy(update={'model_id':m.model_id})
        _run(p,m,kind=kind)
    c=p/'c.sqlite';e=p/'ev'/'certificates'
    def gate(expected=2, pages=False):
        return check_release(c,e,expected,p if pages else None)
    check('clean fixture passes',not gate())
    with patch('sys.argv',['fingerprint','--cache',str(c),'--certs',str(e)]):
        assert fp.main()==0
    assert demo.main(['--cache',str(c),'--certs',str(e)])==0
    check('clean exports pass',not gate(pages=True))
    s=p/'demo/index.html'; original_page=s.read_bytes(); s.write_bytes(b'test')
    check('stale demo blocks page check',bool(gate(pages=True)))
    s.write_bytes(original_page)
    check('optional total catches count mismatch',bool(gate(21)))
    ev=sorted(e.glob('PRT-*.json'))
    old=ev[0].read_bytes();ev[0].unlink()
    part=demo.build_demo(c,e)
    txt=demo.render(part,'../ev/certificates')
    check('missing one proof JSON blocks release',bool(gate()))
    check('partial evidence is explicit even with one certificate left', part['evidence']=='partial' and 'evidence incomplete' in txt.lower(), f"state={part['evidence']},count={len(part['certificates'])}")
    ev[0].write_bytes(old)
    with contextlib.closing(sqlite3.connect(c)) as db:
        rs=demo._registrations(db)
        r=next(x for x in rs if x['experiment']=='d')
        row=db.execute('SELECT body FROM registrations WHERE registration_id=?',(r['rid'],)).fetchone()[0]
        parsed=json.loads(row)
        assert not parsed['candidates']
        parsed['model_spec']='groq:different-label'
        db.execute("UPDATE registrations SET body=? WHERE registration_id=?",(json.dumps(parsed),r['rid']));db.commit()
        check('table withheld if registration ID is inconsistent',demo.build_demo(c,e)['boundary'] is None)
        check('gate rejects registration ID mismatch',bool(gate()))
        db.execute("UPDATE registrations SET body=? WHERE registration_id=?",(row,r['rid']));db.commit()
        for field,value in [('variant_id','wrong-row'),('error','timeout')]:
            db.execute('BEGIN')
            db.execute('UPDATE responses SET '+field+'=? WHERE namespace=?',(value,r['namespace']))
            db.commit()
            check(field+' mismatch blocks gate',bool(gate()))
            check(field+' mismatch withholds affected table',not demo.build_demo(c,e)['boundary'])
            # Restore only the isolated synthetic fixture, never a user database.
            db.execute('DELETE FROM responses WHERE namespace=?',(r['namespace'],));db.commit()
            db.execute('ATTACH DATABASE ? AS orig',(str(p/'source.sqlite'),))
            db.execute('INSERT INTO responses SELECT * FROM orig.responses WHERE namespace=?',(r['namespace'],))
            db.commit();db.execute('DETACH DATABASE orig')
        db.execute("UPDATE responses SET raw=raw||' ' WHERE namespace=?",(r['namespace'],));db.commit()
        check('raw change in zero-candidate table prevents display',not demo.build_demo(c,e)['boundary'])
        check('raw change blocks gate',bool(gate()))
    os.chdir(root)
if __name__=='__main__':
    orig=_run
    def snap(p,*a,**kw):
        result=orig(p,*a,**kw)
        if kw.get('kind')=='d':
            with contextlib.closing(sqlite3.connect(p/'c.sqlite')) as a1,contextlib.closing(sqlite3.connect(p/'source.sqlite')) as b1:a1.backup(b1)
        return result
    _run=snap
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        try:stage(Path(tmp))
        finally:os.chdir(root)
    print(dict(cnt));sys.exit(1 if cnt['flag'] else 0)
