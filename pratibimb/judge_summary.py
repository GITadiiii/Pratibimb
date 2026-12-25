"""Recompute the published descriptive fix table. First run: python -m pratibimb.export --verify results"""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
from .core.runner import ResponseCache

from . import demo

STEPS = ("none", "checklist", "validated", "guarded")


def summary(folder=Path("results")):
    """Read the shipped paired experiment only. Count cases, NOT independent people."""
    db = Path(folder) / "answers.sqlite"
    cache = ResponseCache(db, read_only=True)
    with closing(cache.db) as conn:
        regs = [r for r in demo._registrations(conn) if r["experiment"] == "m-checklist+validate"
                and r["model"] == "ollama:qwen3:4b" and r["seed"] == 81 and r["n"] == 10]
        if len(regs) != 1:
            raise ValueError("Required matched Qwen registration not unique or unavailable")
        reg, = regs
        rid = reg["rid"]
        issues = demo.table_problems(cache, rid)
        if issues:
            raise ValueError(str(issues))
        body = json.loads(conn.execute("SELECT body FROM registrations WHERE registration_id=?", (rid,)).fetchone()[0])
        (ns,), = conn.execute("SELECT namespace FROM manifests WHERE registration_id=?", (rid,)).fetchall()
        held = dict(reg, namespace=ns, seed=body['confirm_seed'])
        if held["seed"] != 8081:
            raise ValueError("Unexpected confirmation seed")
        all_rows = []
        for phase, run in [("Discovery", reg), ("Confirmation", held)]:
            info = demo.fixes_data(conn, [run])
            rows = [(rule, c["truth"], {k: v[k]["decision"] for k in STEPS})
                    for a in info["cells"].values() for rule, points in a.items()
                    for c in points for v in c["cols"].values()]
            if len(rows) != 360 or any(v not in ("ELIGIBLE", "INELIGIBLE")
                                       for _, _, answers in rows for v in answers.values()):
                raise ValueError(f"{phase}: incomplete evidence")
            all_rows.extend(rows)
            describe(phase, rows)
        describe("Pooled (descriptive only)", all_rows)
        corrected = sum(v["validated"] != t and v["guarded"] == t for _, t, v in all_rows)
        harmed = sum(v["validated"] == t and v["guarded"] != t for _, t, v in all_rows)
        residual = Counter(rule for rule, t, v in all_rows if v["guarded"] != t)
        print("Debt veto vs validated:", corrected, "corrected,", harmed, "new errors.")
        print("Remaining errors by rule:", dict(sorted(residual.items())))
        return len(all_rows), corrected, harmed, residual


def describe(label, rows):
    counts = [sum(v[k] == t for _, t, v in rows) for k in STEPS]
    print(label + ": " + " | ".join(f"{k}: {n}/{len(rows)} ({100*n/len(rows):.1f}%)"
                                      for k, n in zip(STEPS, counts)))


if __name__ == "__main__":
    summary()
