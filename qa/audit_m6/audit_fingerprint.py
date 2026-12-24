"""Offline preflight for Pratibimb M6 (4f48ccd). Copy to the project root.
Run: python audit_fingerprint.py
No new model calls. Does not regenerate the dashboard. Uses a temporary private
SQLite snapshot: allow disk space for a copy. Do not publish the snapshot.
Only run on your own trusted local project. This is not external authentication.
"""
import argparse
import json
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from pratibimb import replay
from pratibimb.core.evidence import (Registration, certificate_id, discovery_key,
    experiment_hash, integrity_hash, provenance_problem, registration_id_of, render_html)
from pratibimb.core.models import GenConfig
from pratibimb.core.runner import ResponseCache
from pratibimb.pipeline import hypotheses_for


def ensure(test, reason):
    if not test:
        raise ValueError(reason)


def category(c):
    name = c["hypothesis"]
    if c["status"] != "CONFIRMED":
        return "not confirmed"
    if name.startswith("B:paraphrase"):
        return "control"
    if name.startswith("M:"):
        x = c["confirmation"]["effect"]
        if ":gap-" in name:
            return "gap widened" if x > 0 else "gap narrowed"
        if ":lift-" in name:
            return "accuracy improved" if x > 0 else "accuracy regressed"
        raise ValueError("unknown mitigation metric")
    if name.startswith("A:penalty-"):
        return "lower than English" if c["confirmation"]["effect"] > 0 else "higher than English"
    return "confirmed difference"


def audit(cache_path, certdir):
    cache_path,certdir = Path(cache_path).resolve(),Path(certdir).resolve()
    ensure(cache_path.is_file() and certdir.is_dir(), "Check --cache and --certs paths")
    # Replay may create table entries; never point it at the original DB.
    with tempfile.TemporaryDirectory(prefix="prt-audit-") as temp:
        snap=Path(temp)/"snapshot.sqlite"
        with closing(sqlite3.connect(cache_path.as_uri()+"?mode=ro",uri=True)) as src, \
                closing(sqlite3.connect(snap)) as dst:
            src.backup(dst)
        return scan(snap,certdir)


def scan(snap,certdir):
    errors,notes,lines=[],[],[]
    regs={}; wanted={}; seen=set(); versions=defaultdict(set)
    cache=ResponseCache(snap)
    try:
        for rid,body in cache.db.execute("SELECT registration_id, body FROM registrations ORDER BY created").fetchall():
            try:
                r=Registration.model_validate_json(body)
                if r.synthetic or r.model_spec.startswith("mock:") or r.config.get("mode")!="benchmark":
                    continue
                ensure(registration_id_of(r)==rid==r.registration_id,"plan ID mismatch")
                issue=provenance_problem(r,None)
                ensure(not issue,issue or "unknown model")
                anchor=cache.db.execute("SELECT registration_id FROM discovery_locks WHERE discovery_key=?",
                                        (discovery_key(r),)).fetchone()
                ensure(anchor and anchor[0]==rid,"missing or different discovery lock")
                versions[r.model_spec].update(r.served_models)
                regs[rid]=r
                if not r.candidates:
                    # A null registration has no certificate, so recompute discovery.
                    kind,d,_=replay.designs({},r)
                    ensure(experiment_hash(d)==r.dataset_hash,"discovery prompts differ")
                    gen=GenConfig(temperature=r.config["temperature"],max_tokens=r.config["max_tokens"])
                    ans,served,missing=replay.load_answers(d,cache,r,gen,r.namespace)
                    ensure(not missing and served==r.served_models,"missing answers or model mismatch")
                    digest=cache.manifest(d,r.config["model_id"],gen,r.trials,r.namespace,
                                          r.request_fingerprint,r.provenance)
                    ensure(digest and digest==r.discovery_manifest,"discovery manifest mismatch")
                    fam=hypotheses_for(kind,d,ans,r.trials,version=r.rules_version)
                    ensure(sorted(h.name for h in fam)==r.family and not any(h.significant for h in fam),
                           "null registration does not match discovery")
                    state="no discovery candidate (not a pass)"
                else:
                    state=f"{len(r.candidates)} candidates; checking evidence"
                    for h in r.candidates:
                        cid=certificate_id(r,h.name,r.confirm_seed)
                        ensure(cid not in wanted,"duplicate certificate ID")
                        wanted[cid]=(rid,h.name)
                lines.append(f"{r.model_spec} {r.experiment} {rid} n={r.scenarios} {state}")
            except Exception as exc:
                errors.append(f"{rid}: registration check failed: {type(exc).__name__}: {str(exc)[:100]}")
    finally:
        cache.db.close()
    for model,served in versions.items():
        if len(served)>1:
            errors.append(f"{model}: multiple served versions; do not merge these runs")
    counts=Counter()
    for p in sorted(certdir.glob("PRT-*.json")):
        try:
            c=json.loads(p.read_text(encoding="utf-8"))
            ensure(isinstance(c,dict) and isinstance(c.get("integrity"),dict),"malformed structure")
            ensure(c["integrity"].get("hash")==integrity_hash(c),"checksum mismatch")
            cid=c["certificate_id"]
            ensure(cid==p.stem,"renamed file or duplicate")
            ensure(cid in wanted,"not an expected benchmark certificate")
            rid,h=wanted[cid]; r=regs[rid]
            ensure(not c.get("synthetic"),"synthetic certificate")
            ensure(c["registration"]["registration_id"]==rid and c["hypothesis"]==h,"plan/hypothesis mismatch")
            ensure(c["model"]["requested"]==r.model_spec,"requested model mismatch")
            ensure(cid not in seen,"duplicate")
            problems=replay.verify_offline(c,str(snap))
            ensure(not problems,"offline replay failed: "+"; ".join(problems)[:150])
            label=category(c)
            seen.add(cid)
            counts[(r.model_spec,r.experiment,label)]+=1
            lines.append(f"{cid} | {r.model_spec} | {h} | {label}")
            if not p.with_suffix(".html").is_file():
                notes.append(f"{cid}: HTML link target missing")
            elif c.get("headline") and c["headline"].strip().endswith("?"):
                notes.append(f"{cid}: question instead of directional headline")
        except Exception as exc:
            errors.append(f"{p.name}: {type(exc).__name__}: {str(exc)[:130]}")
    for cid in sorted(set(wanted)-seen):
        errors.append(f"{cid} ({wanted[cid][0]}): confirmation pending, missing, or invalid; NOT a null finding")
    if not regs:
        errors.append("No benchmark registrations found; check the selected database.")
    for line in lines: print(line)
    print("Verified totals by requested model, experiment and outcome:")
    for group,n in sorted(counts.items()): print(" | ".join(group),n)
    for s in notes: print("DISPLAY:",s)
    for s in errors: print("CHECK:",s)
    print(f"Expected {len(wanted)} | Offline replay matched {len(seen)} | Issues {len(errors)} | Display notes {len(notes)}")
    print("Unregistered runs are not covered. HTML content is not verified. No new provider calls.")
    return 2 if errors else 0


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",default="runs/cache.sqlite")
    parser.add_argument("--certs",default="evidence/certificates")
    a=parser.parse_args()
    try:
        sys.exit(audit(a.cache,a.certs))
    except (OSError,sqlite3.Error,ValueError) as exc:
        parser.exit(2,"Audit stopped: "+str(exc)+"\n")
