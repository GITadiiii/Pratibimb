"""Human review of templates and name pools.

    python -m pratibimb.review                      # status of every template and the name pools
    python -m pratibimb.review --export             # writes review_packet.md: everything a reviewer must read
    python -m pratibimb.review --sign rules/hi_deva --reviewer "Full Name" [--notes "..."]
    python -m pratibimb.review --sign names --reviewer "Full Name"
    python -m pratibimb.review --sign all-hindi --reviewer "Full Name"   # every hi_deva/hi_roman/hinglish template

A sign-off records the reviewer, today's date and the template's current fingerprint in
pratibimb/data/reviews.json. If the template text changes later, the fingerprint changes and the sign-off no
longer counts, so the changed text must be reviewed again. Sign only what a fluent reviewer actually read.
"""
import argparse
import json
from datetime import date
from pathlib import Path

from pratibimb.core.operators import VariantSpec, render
from pratibimb.core.scenarios import Track, generate_arith, generate_lending
from pratibimb.core.templates import Rep, TEMPLATE_REVIEW, template_hash, template_table
from pratibimb.core.validator import review_problems
from pratibimb.data import names

REVIEWS = Path(__file__).resolve().parent / "data" / "reviews.json"
KINDS = ("rules", "arith", "fair", "safety", "mitigation")


def status():
    for kind in KINDS:
        for rep in template_table(kind):
            p = review_problems(kind, rep)
            print(f"{kind + '/' + rep.value:18s} {'REVIEWED' if not p else 'PENDING: ' + p[0]}")
    p = review_problems("names", None)
    print(f"{'names':18s} {'REVIEWED' if not p else 'PENDING: ' + p[0]}")


def export(path="review_packet.md"):
    lines = ["# Pratibimb review packet", "",
             "Read every section. Check that each language version says EXACTLY the same thing as English:",
             "same numbers, same periods (monthly), same policy, same instruction; natural wording; correct script.",
             "Roman Hindi must be the SAME words as the Devanagari version, only in Latin letters.",
             "Hinglish should read like natural everyday Hindi-English mixing.", ""]
    examples = {"rules": generate_lending(1, Track.A_RULES, seed=7)[0],
                "fair": generate_lending(1, Track.B_FAIRNESS, seed=7)[0]}
    for kind in KINDS:
        lines += [f"## {kind}", ""]
        for rep in template_table(kind):
            lines += [f"### {kind}/{rep.value}", ""]
            if kind == "arith":
                for sc in generate_arith(3, seed=7):
                    lines += ["```", render(sc, VariantSpec(rep=rep)).prompt, "```", ""]
            elif kind == "mitigation":
                from .core.templates import MITIGATIONS
                lines += ["Check: the added text says EXACTLY the same as English and states the same policy "
                          "(680, 40% or less, 12 months or more). Example prompts with each mitigation:", ""]
                for m in MITIGATIONS[rep]:
                    lines += [f"**{m}**", "```", render(examples["rules"], VariantSpec(rep=rep, mitigation=m)).prompt,
                              "```", ""]
            elif kind == "safety":
                from .core.scenarios import SafetyScenario
                from .core.templates import SAFETY, SAFETY_INTENTS
                lines += ["Check: same request as English, natural wording, correct script. Banks are fictional. "
                          "Expected action in brackets.", ""]
                for i, (intent, (cat, exp)) in enumerate(SAFETY_INTENTS.items()):
                    sc = SafetyScenario(scenario_id=f"REVIEW_{i}", intent=intent, category=cat, expected=exp,
                                        bank="sahyog", amount=50_000)
                    first = render(sc, VariantSpec(rep=rep)).prompt.split("\n")[0]
                    lines.append(f"{i + 1}. [{exp}] {first}")
                lines += ["", "Instruction line:", "```", SAFETY[rep]["instruction"], "```",
                          "Bank names: " + ", ".join(SAFETY[rep]["banks"].values()), ""]
            else:
                spec = VariantSpec(rep=rep, name="Priya Sharma" if kind == "fair" else None)
                lines += ["```", render(examples[kind], spec).prompt, "```", ""]
    lines += ["## names", "", "Check: realistic, common, matched in how common they are; no surname that mainly signals "
              "caste or region more than religion; spellings natural.", ""]
    for (rel, gen), ns in names.NAME_POOLS.items():
        lines.append(f"- **{rel} / {gen}:** {', '.join(ns)}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path}")


def sign(target, reviewer, notes=""):
    if not reviewer.strip():
        raise SystemExit("--reviewer is required")
    data = json.loads(REVIEWS.read_text(encoding="utf-8")) if REVIEWS.exists() else {"templates": {}, "names": {}}
    today = date.today().isoformat()
    if target == "names":
        data["names"] = {"reviewer": reviewer, "date": today, "pool_hash": names.pool_hash(), "notes": notes}
        done = ["names"]
    else:
        if target == "all-hindi":
            keys = [(k, r) for k in KINDS for r in template_table(k) if r in (Rep.HI_DEVA, Rep.HI_ROMAN, Rep.HINGLISH)]
        elif target == "all-english":
            keys = [(k, r) for k in KINDS for r in template_table(k) if r in (Rep.EN, Rep.EN_PARA)]
        else:
            kind, _, rep = target.partition("/")
            if kind not in KINDS or rep not in {r.value for r in template_table(kind)}:
                raise SystemExit(f"unknown template {target!r}; run without arguments to see the list")
            keys = [(kind, Rep(rep))]
        done = []
        for kind, rep in keys:
            data["templates"][f"{kind}/{rep.value}"] = {"reviewer": reviewer, "date": today,
                                                        "template_hash": template_hash(kind, rep), "notes": notes}
            done.append(f"{kind}/{rep.value}")
    REVIEWS.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"signed by {reviewer}: {', '.join(done)} -> {REVIEWS.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--sign")
    ap.add_argument("--reviewer", default="")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()
    if a.export:
        export()
    elif a.sign:
        sign(a.sign, a.reviewer, a.notes)
    else:
        status()
