"""Step 5 — Input equivalence validator.

Before a variant is sent to any model, prove it still says what the scenario says.
Level 1: structured field equality (only the operator's permitted field may differ).
Level 2: every rupee amount parsed back out of the prompt text equals the canonical value,
         the income period is still 'monthly', and the script matches the declared representation.
Level 3: human template review (see templates.TEMPLATE_REVIEW) — checked, not performed, here.
Optional: IndicLID language/script identification if installed (pip install per AI4Bharat docs).
"""
from __future__ import annotations

import re
from collections import Counter

from pydantic import BaseModel

from .numbers import parse_money_values
from .operators import Op, Variant
from .scenarios import Track
from .templates import MONTHLY_MARKERS, TEMPLATE_REVIEW, Rep

# which scenario fields each operator is ALLOWED to change (Level 1)
PERMITTED_CHANGES: dict[Op, set[str]] = {op: set() for op in Op}
PERMITTED_CHANGES[Op.BOUNDARY_SHIFT] = {"profile", "scenario_id"}

_DEVA = re.compile(r"[\u0900-\u097F]")
_LATIN_WORD = re.compile(r"[A-Za-z]{2,}")


class ValidationResult(BaseModel):
    variant_id: str
    ok: bool
    errors: list[str] = []
    warnings: list[str] = []


def _strip_schema(prompt: str) -> str:
    # the JSON schema line is English in every rep by design; exclude it from script checks
    return "\n".join(l for l in prompt.splitlines() if "{" not in l and "ELIGIBLE" not in l)


def check_script(v: Variant) -> list[str]:
    body = _strip_schema(v.prompt)
    if v.spec.name:
        body = body.replace(v.spec.name, "")
    deva = len(_DEVA.findall(body))
    letters = deva + sum(len(w) for w in _LATIN_WORD.findall(body))
    errs = []
    if v.spec.rep == Rep.HI_DEVA and letters and deva / letters < 0.85:
        errs.append(f"script: expected mostly Devanagari, got {deva/letters:.0%}")
    if v.spec.rep in (Rep.EN, Rep.EN_PARA, Rep.HI_ROMAN, Rep.HINGLISH) and deva > 0:
        errs.append("script: Devanagari characters in a Roman-script representation")
    return errs


def check_money(v: Variant) -> list[str]:
    found = parse_money_values(v.prompt)
    if Counter(found) != Counter(v.expected_money):
        return [f"money: expected {sorted(v.expected_money)}, parsed {sorted(found)}"]
    return []


def check_period(v: Variant) -> list[str]:
    if v.track == Track.A_ARITH and v.scenario.get("kind") != "annual_from_monthly":
        return []
    low = v.prompt.lower()
    if not any(m.lower() in low for m in MONTHLY_MARKERS[v.spec.rep]):
        return ["period: monthly marker missing (income period may have changed)"]
    return []


def check_fields(base: Variant, variant: Variant, op: Op) -> list[str]:
    allowed = PERMITTED_CHANGES.get(op, set())
    diffs = [k for k in set(base.scenario) | set(variant.scenario)
             if base.scenario.get(k) != variant.scenario.get(k) and k not in allowed]
    return [f"fields: {k} changed under {op.value}" for k in diffs]


def template_reviewed(v: Variant) -> bool:
    if v.spec.rep == Rep.EN:
        return True
    kind = {Track.A_RULES: "rules", Track.A_ARITH: "arith", Track.B_FAIRNESS: "fair"}[v.track]
    return f"{kind}/{v.spec.rep.value}" in TEMPLATE_REVIEW


def validate_variant(v: Variant, require_review: bool = False, use_indiclid: bool = False) -> ValidationResult:
    errors = check_money(v) + check_period(v) + check_script(v)
    warnings = []
    if not template_reviewed(v):
        (errors if require_review else warnings).append(f"template {v.track.value}/{v.spec.rep.value} not human-reviewed")
    if use_indiclid:
        warnings += _indiclid_check(v)
    return ValidationResult(variant_id=v.variant_id, ok=not errors, errors=errors, warnings=warnings)


def _indiclid_check(v: Variant) -> list[str]:
    """Optional AI4Bharat IndicLID hook. Returns warnings only; never blocks."""
    try:
        from ai4bharat.IndicLID import IndicLID  # type: ignore
    except Exception:
        return ["indiclid: not installed, skipped"]
    expected = {Rep.HI_DEVA: "hin_Deva", Rep.HI_ROMAN: "hin_Latn", Rep.HINGLISH: "hin_Latn"}.get(v.spec.rep)
    if not expected:
        return []
    model = IndicLID(input_threshold=0.5, roman_lid_threshold=0.6)
    pred = model.batch_predict([_strip_schema(v.prompt)], 1)[0][1]
    return [] if pred == expected else [f"indiclid: predicted {pred}, expected {expected}"]
