"""Offline M7.1 gate for the judge-facing local demo. Use in the repository root.
The source SQLite DB is only opened read-only. No network or live provider.
Only run on private, synthetic benchmark evidence you are authorised to inspect.
"""
import argparse
import gc
import json
import os
import tempfile
from contextlib import closing
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so it runs from qa/audit_m71
from pratibimb import demo, fingerprint as fp
from pratibimb.core.evidence import Registration, registration_id_of, render_html, experiment_hash
from pratibimb.core.models import GenConfig
from pratibimb.core.runner import ResponseCache
from pratibimb.pipeline import build_experiment


def verify_discovery(cache,reg):
    problems=[]
    exp=build_experiment(reg.experiment,reg.scenarios,reg.discovery_seed)
    if experiment_hash(exp)!=reg.dataset_hash:
        return ["design differs"]
    if reg.trials!=1: problems.append("table only shows trial zero")
    if len(reg.served_models)!=1: problems.append("missing or multiple served versions")
    gen=GenConfig(temperature=reg.config["temperature"],max_tokens=reg.config["max_tokens"])
    mid=reg.config["model_id"]
    args=(reg.namespace,reg.request_fingerprint,reg.provenance)
    if not reg.discovery_manifest or cache.manifest(exp,mid,gen,reg.trials,*args)!=reg.discovery_manifest:
        problems.append("discovery manifest missing or mismatched")
    invalid=0
    for v in exp.variants:
        k=ResponseCache.key(mid,gen,v.prompt,0,*args)
        row=cache.db.execute("SELECT raw,resolved_model,error,provider_flag,variant_id,model_id,namespace,trial_id "
                             "FROM responses WHERE key=?",(k,)).fetchone()
        if (not row or not row[0] or row[1] not in reg.served_models or row[2] or row[3]
                or row[4:]!=(v.variant_id,mid,reg.namespace,0)):
            invalid+=1
    if invalid: problems.append(f"{invalid} missing/failed/ambiguous cells (withhold this table)")
    return problems


def check_release(source,certs,expected=None,root=None):
    source,certs=Path(source),Path(certs)
    if not source.is_file() or not certs.is_dir():
        return ["Missing original cache or certificates. Source checkout alone is not evidence."]
    issues=[]
    with tempfile.TemporaryDirectory(prefix="prt-release-",ignore_cleanup_errors=True) as tmp:
        snapshot=fp._snapshot(source,Path(tmp))
        regs=fp.load_registrations(snapshot)
        ok,bad=fp.load_certificates(certs,snapshot)
        board=fp.build(regs,ok,bad,fp.unregistered_runs(snapshot,regs),replay_checked=True)
        verified={}
        for row in board["invalid_registrations"]:
            issues.append("invalid registration "+row['registration_id'])
        for row in board["rejected_certificates"]:
            issues.append("rejected certificate "+row['certificate_id'])
        for dims in board["models"].values():
            for cell in dims.values():
                for test in cell["tests"]:
                    for x in test["missing"]:
                        issues.append("missing certificate "+x["certificate_id"])
                    for x in test["findings"]:
                        if x["status"]=="CONFIRMED" and x["replay_verified"]:
                            cid=x["certificate_id"]
                            verified[cid]=x["class"]
        for cid in sorted(verified):
            page=certs/(cid+'.html')
            if not page.is_file():
                issues.append("missing proof page: "+cid)
            else:
                original=json.loads(page.with_suffix('.json').read_text(encoding="utf-8"))
                if page.read_text(encoding="utf-8")!=render_html(original).replace("\r\n","\n"):
                    issues.append("different or older HTML: "+cid+" (do not show until reconciled)")
        if not verified: issues.append('No registered replay-verified findings. No zero/pass claim.')
        if expected is not None and len(verified)!=expected:
            issues.append(f'expected {expected} confirmed IDs but found {len(verified)}; investigate, never force a count')
        print("Replayed confirmed:",len(verified))
        from collections import Counter
        print("Classes:",dict(Counter(verified.values())))
        print("Unregistered runs (not evidence):",len(board.get("unregistered_runs", [])))
        stems={q.stem for q in certs.glob("PRT-*.json")}
        stray=sorted(q.name for q in certs.iterdir() if not (q.suffix in (".json",".html") and q.stem in stems))
        for name in stray:
            print("NOTE: not a certificate pair, keep out of any export:",name)
        cache=ResponseCache(snapshot)
        try:
            rows=demo._registrations(cache.db)
            selected=[r for r in rows if r["experiment"] in ("d","m-checklist+validate")]
            seen=set()
            if not selected: issues.append("no registered demo discovery tables")
            for row in selected:
                rid=row['rid']
                reg=Registration.model_validate_json(cache.load_registration(rid))
                if reg.registration_id!=rid or registration_id_of(reg)!=rid:
                    issues.append(rid+": registration mismatch")
                if row['experiment']=='d':
                    key=(row['model'],row['seed'],row['n'])
                else:
                    key=("only-first-fix",)
                if key in seen:
                    issues.append(rid+": ambiguous selection; use one explicit registration per display slot")
                seen.add(key)
                problems=verify_discovery(cache,reg)
                print(rid,row["model"],row["experiment"],row["n"],row["seed"],"CHECK" if problems else "matched")
                issues.extend(rid+": "+s for s in problems)
        finally:
            cache.db.close()
        if not issues:
            data=demo.build_demo(snapshot,certs)
            if dict((c['id'],c['class']) for c in data["certificates"])!=verified:
                issues.append("demo IDs/classes differ from replay")
            if not data['boundary'] or not data['fixes']:
                issues.append("missing boundary or mitigation view")
            if root:
                root=Path(root).resolve()
                for sub,page in (('demo',lambda href:demo.render(data,href)),('dashboard',lambda href:fp.render_html(board,href))):
                    target=root/sub/'index.html'
                    try:
                        (certs.resolve()).relative_to(root)
                    except ValueError:
                        issues.append("proof pages outside export root: not portable")
                        break
                    href=Path(os.path.relpath(certs.resolve(),target.parent)).as_posix()
                    if not target.is_file() or target.read_text(encoding='utf-8')!=page(href).replace('\r\n','\n'):
                        issues.append(f"stale/missing {sub}/index.html; rebuild after freezing")
                score=root/'dashboard'/'fingerprint.json'
                if not score.is_file() or json.loads(score.read_text(encoding='utf-8'))!=json.loads(json.dumps(board)):
                    issues.append("dashboard/fingerprint.json missing or out of date")
        gc.collect()
    return issues


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',default='runs/cache.sqlite')
    p.add_argument('--certs',default='evidence/certificates')
    p.add_argument('--expected',type=int,help='optional frozen total, not a statistical threshold')
    p.add_argument('--check-pages',action='store_true',help='also compare demo and dashboard exports under current repo root')
    a=p.parse_args()
    try:
        issues=check_release(a.cache,a.certs,a.expected,Path.cwd() if a.check_pages else None)
    except Exception as e:
        print("STOP: incomplete gate:",type(e).__name__,str(e)[:160])
        return 2
    for msg in issues: print("CHECK:",msg)
    if issues:
        print("STOP: use last verified offline copy only. A stale HTML page need not mean the JSON is wrong.")
        return 1
    print("PASS: local consistency checks only. Inspect links, privacy and replay on a second machine.")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
