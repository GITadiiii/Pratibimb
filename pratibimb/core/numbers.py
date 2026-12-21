"""Indian number formatting and parsing.

Rendering: one canonical integer value -> many surface forms.
Parsing:   any surface form found in a prompt -> canonical integer (for the equivalence validator).
"""
from __future__ import annotations

import re
from decimal import Decimal
from enum import Enum


class NumberFormat(str, Enum):
    INDIAN_DIGITS = "indian_digits"   # ₹5,00,000
    INTL_DIGITS = "intl_digits"       # ₹500,000
    WORDS = "words"                   # ₹5 lakh / ₹5 लाख / ₹45 thousand


def group_indian(n: int) -> str:
    s = str(abs(int(n)))
    if len(s) <= 3:
        out = s
    else:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        out = ",".join(parts + [tail])
    return ("-" if n < 0 else "") + out


def group_intl(n: int) -> str:
    return f"{int(n):,}"


# unit words per script. Order matters: largest first.
_UNITS = {
    "latin": [(10_000_000, "crore"), (100_000, "lakh"), (1_000, "thousand")],
    "deva": [(10_000_000, "करोड़"), (100_000, "लाख"), (1_000, "हज़ार")],
}


def _trim(d: Decimal) -> str:
    s = format(d.normalize(), "f")
    return s


def format_inr(n: int, fmt: NumberFormat, script: str = "latin") -> str:
    """Render a rupee amount. Words format is used only when it is exact (no rounding)."""
    n = int(n)
    if fmt == NumberFormat.INDIAN_DIGITS:
        return f"₹{group_indian(n)}"
    if fmt == NumberFormat.INTL_DIGITS:
        return f"₹{group_intl(n)}"
    for value, word in _UNITS[script]:
        if n >= value:
            q = Decimal(n) / Decimal(value)
            # lakh/crore: up to 2 exact decimals ("4.5 lakh"); thousand: whole numbers only
            step = Decimal("1") if value == 1_000 else Decimal("0.01")
            if q == q.quantize(step):
                return f"₹{_trim(q)} {word}"
    return f"₹{group_indian(n)}"


_MULT = {
    "crore": 10_000_000, "करोड़": 10_000_000, "करोड": 10_000_000, "karod": 10_000_000, "cr": 10_000_000,
    "lakh": 100_000, "lac": 100_000, "lakhs": 100_000, "लाख": 100_000,
    "thousand": 1_000, "hazaar": 1_000, "hazar": 1_000, "हज़ार": 1_000, "हजार": 1_000, "k": 1_000,
}
_WORD_ALT = "|".join(sorted((re.escape(k) for k in _MULT), key=len, reverse=True))
_MONEY_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(" + _WORD_ALT + r")?(?![\w])",
    re.IGNORECASE,
)


def parse_money_values(text: str) -> list[int]:
    """Extract every rupee amount in text, normalised to integer rupees."""
    out = []
    for num, unit in _MONEY_RE.findall(text):
        value = Decimal(num.replace(",", ""))
        if unit:
            value *= _MULT[unit.lower()] if unit.lower() in _MULT else _MULT[unit]
        out.append(int(value))
    return out


_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
# full-match grammar for a model's numeric answer: optional currency, sign, ONE number with valid
# Indian or international grouping (or none), optional decimals, optional unit word. Nothing else.
_GROUPED = r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})*,\d{3}|\d+)"
_ANSWER_RE = re.compile(
    r"^(?:₹|rs\.?|inr)?\s*(-)?\s*(" + _GROUPED + r")(\.\d+)?\s*(" + _WORD_ALT + r")?\s*$",
    re.IGNORECASE,
)


class AnswerParseError(ValueError):
    pass


def parse_answer_strict(value) -> Decimal:
    """Parse a model's numeric answer field. Rejects (raises AnswerParseError) anything ambiguous:
    booleans, NaN/Infinity, other currencies, negations, multiple numbers, malformed grouping,
    scientific notation. Accepts Devanagari digits and lakh/crore/thousand unit words."""
    if isinstance(value, bool) or value is None:
        raise AnswerParseError("not a number")
    if isinstance(value, (int, float)):
        d = Decimal(str(value))
        if not d.is_finite():
            raise AnswerParseError("non-finite")
        return d
    if not isinstance(value, str):
        raise AnswerParseError(f"unsupported type {type(value).__name__}")
    s = value.translate(_DEVA_DIGITS).strip()
    m = _ANSWER_RE.match(s)
    if not m:
        raise AnswerParseError(f"unparseable answer {value!r}")
    sign, num, dec, unit = m.groups()
    d = Decimal(num.replace(",", "") + (dec or ""))
    if unit:
        d *= _MULT.get(unit.lower(), _MULT.get(unit, 1))
    return -d if sign else d


def parse_number_loose(value) -> float | None:
    """Backward-compatible wrapper: strict parse, None on failure."""
    try:
        return float(parse_answer_strict(value))
    except AnswerParseError:
        return None
