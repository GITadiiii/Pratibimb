"""Tests of the extra local audit gate itself, not counted in product release cases."""
import json
from test_pratibimb_audit import sample, _reviewed, patch, _run, EnglishIgnoresCredit
from release_gate import check_release
from pratibimb import demo, fingerprint

def test_fresh_fixture_then_swapped_page(sample):
    p,c,ev,db,r=sample
    model=EnglishIgnoresCredit()
    model.generate=lambda *a,**kw: model.ref.generate(*a,**kw).model_copy(update={"model_id":model.model_id,"resolved_model":"fake"})
    _run(p,model,kind='d')
    assert not check_release(c,ev,expected=2)
    with patch("sys.argv",["fingerprint","--cache",str(c),"--certs",str(ev)]):
        assert fingerprint.main()==0
    assert demo.main(["--cache",str(c),"--certs",str(ev)])==0
    assert not check_release(c,ev,2,p)
    a,b=sorted(ev.glob("PRT-*.html"))
    a.write_bytes(b.read_bytes())
    assert any("HTML" in m for m in check_release(c,ev,2))

def test_changed_table_answers(sample):
    p,c,ev,db,r=sample
    db.execute("UPDATE responses SET raw=raw||' ' WHERE namespace=?",(r['namespace'],))
    db.commit()
    assert any('manifest' in m for m in check_release(c,ev,2))

def test_missing_storage_is_a_stop(tmp_path):
    assert check_release(tmp_path/"missing",tmp_path/"missing")
