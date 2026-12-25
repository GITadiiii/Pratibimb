"""Office-to-judge regressions. No network, model, key or external database."""
import hashlib
import json
import sqlite3

from pratibimb import export, fingerprint, replay
from pratibimb.portable import offline_command
from tests.test_m7_demo import _reviewed  # noqa: F401
from tests.test_m8_export import _make


def _db_hash(db):
    return hashlib.sha256(db.read_bytes()).hexdigest()


def test_judge_replay_repeatable_without_writes(tmp_path, monkeypatch, _reviewed):
    out, meta = _make(tmp_path, monkeypatch)
    db = out / "answers.sqlite"
    before = _db_hash(db)
    for cid in meta["confirmed"]:
        p = out / "certificates" / (cid + ".json")
        cmd = offline_command(cid)
        assert fingerprint.page_matches(p)
        for text in [out / "demo/index.html", out / "dashboard/index.html", p.with_suffix(".html")]:
            assert cmd in text.read_text(encoding="utf-8")
        assert replay.main(cmd.split()[3:]) == 0
        assert _db_hash(db) == before
    assert export.verify(out) == []


def test_missing_discovery_lock_is_not_recreated(tmp_path, monkeypatch, _reviewed):
    out, meta = _make(tmp_path, monkeypatch)
    p = next((out / "certificates").glob("*.json"))
    db = out / "answers.sqlite"
    with sqlite3.connect(db) as s:
        s.execute("DELETE FROM discovery_locks")
    s.close()
    before = _db_hash(db)
    assert any("lock missing" in issue for issue in replay.verify_offline(json.loads(p.read_bytes()), str(db)))
    assert _db_hash(db) == before


def test_missing_db_is_not_created(tmp_path, monkeypatch, _reviewed):
    out, _ = _make(tmp_path, monkeypatch)
    db = tmp_path / "unavailable.sqlite"
    assert replay.main([str(next((out / "certificates").glob("*.json"))), "--cache", str(db)]) == 1
    assert not db.exists()


def test_package_survives_line_ending_conversion(tmp_path, monkeypatch, _reviewed):
    """What a judge downloads: git may store text as LF. The export writes LF, so nothing changes."""
    out, _ = _make(tmp_path, monkeypatch)
    for p in out.rglob("*"):
        if p.is_file() and p.suffix in (".html", ".md", ".json") and p.parent.name != "certificates" or p.suffix == ".html":
            assert b"\r\n" not in p.read_bytes(), p
    for p in out.rglob("*"):                                   # simulate a CRLF->LF checkout of every text file
        if p.is_file() and p.suffix != ".sqlite":
            p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
    assert export.verify(out) == []
