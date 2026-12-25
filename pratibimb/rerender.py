"""Re-create certificate proof pages (.html) from their certificate JSON, which is the evidence.

    python -m pratibimb.rerender --certs evidence/certificates            # report only
    python -m pratibimb.rerender --certs evidence/certificates --write    # rewrite out-of-date pages

The JSON is never changed. A page is rewritten only if its JSON passes the integrity check and its file name matches
its certificate id; the old page is kept next to it as <id>.html.old. Run the release gate afterwards: offline replay
still decides what is shown.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core.evidence import integrity_hash, render_html


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--certs", default="evidence/certificates")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    stale = 0
    for p in sorted(Path(a.certs).glob("PRT-*.json")):
        try:
            c = json.loads(p.read_text(encoding="utf-8"))
            if c["integrity"]["hash"] != integrity_hash(c) or c.get("certificate_id") != p.stem:
                print(f"SKIP {p.stem}: JSON fails integrity or id check (not touched)")
                continue
        except Exception as exc:  # noqa: BLE001
            print(f"SKIP {p.name}: unreadable ({type(exc).__name__})")
            continue
        page, fresh = p.with_suffix(".html"), render_html(c)
        old = page.read_text(encoding="utf-8").replace("\r\n", "\n") if page.is_file() else None
        if old == fresh.replace("\r\n", "\n"):
            continue
        stale += 1
        print(f"{'REWRITE' if a.write else 'OUT OF DATE'} {p.stem}: page {'missing' if old is None else 'differs'}")
        if a.write:
            if old is not None:
                page.with_name(page.name + ".old").write_text(old, encoding="utf-8", newline="\n")
            page.write_text(fresh, encoding="utf-8", newline="\n")
    print(f"{stale} page(s) {'rewritten' if a.write else 'out of date'}; JSON evidence unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
