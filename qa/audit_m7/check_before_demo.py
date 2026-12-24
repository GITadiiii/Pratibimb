"""Conservative offline preflight for Pratibimb M7. Run from repository root.
Never queries a model. Opens original answers read-only; replay uses a temporary SQLite copy.
No files are published, and this script does not modify the original dashboards.
"""
import argparse
import gc
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so it runs from qa/audit_m7
from pratibimb import demo, fingerprint as fp
from pratibimb.core.models import GenConfig
from pratibimb.core.runner import ResponseCache
from pratibimb.core.evidence import Registration, experiment_hash
from pratibimb.pipeline import build_experiment


def check(cache, certs):
    cache, certs = Path(cache), Path(certs)
    if not cache.is_file() or not certs.is_dir():
        return ["Missing answer database or certificate directory. Use the original benchmark machine."]
    issues=[]
    with tempfile.TemporaryDirectory(prefix="prt-qa-",ignore_cleanup_errors=True) as folder:
        snapshot=fp._snapshot(cache,Path(folder))
        regs=fp.load_registrations(snapshot)
        ok,rejected=fp.load_certificates(certs,snapshot)
        board=fp.build(regs,ok,rejected)
        count=0
        for reason in board['rejected_certificates']:
            issues.append("Certificate not counted: "+reason["certificate_id"])
        for r in board["invalid_registrations"]:
            issues.append("Registration not counted: "+r["registration_id"])
        wanted=set()
        for dims in board["models"].values():
            for cell in dims.values():
                for t in cell["tests"]:
                    for miss in t["missing"]:
                        issues.append("Awaiting evidence: "+miss["certificate_id"])
                    for item in t["findings"]:
                        if item["status"]=="CONFIRMED" and item["replay_verified"]:
                            cid=item["certificate_id"]
                            wanted.add(cid)
                            if not (certs/(cid+".html")).is_file():
                                issues.append("Missing HTML proof link: "+cid)
        ids={c["id"] for c in demo.certificates(certs)}
        if not wanted: issues.append("No registered, replayed confirmed findings. Do not present zero as a pass.")
        for cid in sorted(ids-wanted): issues.append("Demo counts unverified finding: "+cid)
        for cid in sorted(wanted-ids): issues.append("Demo omits verified finding: "+cid)
        print(f"Verified confirmed IDs: {len(wanted)}; static demo IDs: {len(ids)}")
        with closing(sqlite3.connect(snapshot)) as db:
            table=demo._registrations(db)
            selected=[r for r in table if r['experiment'] in ('d','m-checklist+validate')]
            if not selected: issues.append('No registered boundary or mitigation examples.')
            if len({(r["n"], r["seed"]) for r in selected if r["experiment"]=="d"})>1:
                print("NOTE: multiple boundary designs. The demo chooses only one; state which models are omitted.")
            if len([r for r in selected if r["experiment"]!="d"])>1:
                print("NOTE: multiple fixes runs; only the first matching run is shown.")
            for row in selected:
                rid=row["rid"]
                item=db.execute("SELECT body FROM registrations WHERE registration_id=?",(rid,)).fetchone()
                reg=Registration.model_validate_json(item[0])
                ns=reg.namespace
                model=reg.config['model_id']
                design=build_experiment(reg.experiment,reg.scenarios,reg.discovery_seed)
                if experiment_hash(design)!=reg.dataset_hash:
                    issues.append(f"{rid}: regenerated prompts do not match the registered design.")
                if reg.trials != 1: issues.append(f"{rid}: multiple trials; the demo displays trial 0 only.")
                config=GenConfig(temperature=reg.config["temperature"],max_tokens=reg.config["max_tokens"])
                expected={v.variant_id:ResponseCache.key(model,config,v.prompt,0,ns,reg.request_fingerprint,reg.provenance)
                          for v in design.variants}
                seen=set()
                bad=long=0
                for k,vid,raw,flag,err,served in db.execute(
                        "SELECT key,variant_id,raw,provider_flag,error,resolved_model FROM responses "
                        "WHERE namespace=? AND model_id=? AND trial_id=0",(ns,model)):
                    if vid in seen or expected.get(vid)!=k or flag or err or not raw or served not in reg.served_models:
                        bad+=1
                    if len(raw or "")>700:long+=1
                    seen.add(vid)
                missing=len(set(expected)-seen)
                from pratibimb.core.runner import ResponseCache as _RC
                _rc = _RC(snapshot)
                try:
                    issues.extend(f"{rid}: {x}" for x in demo.table_problems(_rc, rid))
                finally:
                    _rc.db.close()
                print(f"{rid}: {len(seen)} variant IDs, {missing} missing, {bad} ambiguous/flagged, {long} shortened.")
                if missing or bad: issues.append(f"{rid}: do not trust automatically selected cells. Inspect exact replay instead.")
                if long: print("NOTE: treat long demo replies as previews, not full transcripts.")
                count+=1
        print(f"Inspected {count} discovery registrations for the demo tables.")
        gc.collect()
    return issues


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',default='runs/cache.sqlite')
    ap.add_argument('--certs',default='evidence/certificates')
    args=ap.parse_args()
    try:
        issues=check(args.cache,args.certs)
    except Exception as exc:
        print(f"STOP: preflight incomplete ({type(exc).__name__}): {str(exc)[:210]}")
        return 2
    for issue in issues: print("CHECK:",issue)
    if issues:
        print("STOP: verify these items before showing the offline demo. Missing or partial data is not a finding.")
        return 1
    print("Evidence preflight passed. Rebuild both reports now. Inspect HTML links, counts and examples manually.")
    print("This does not verify previously exported HTML or judge the validity of a live answer.")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
