"""Prompt-only reference model (audit §5).

Unlike the fault-injection mocks, this model NEVER reads the hidden scenario metadata. It parses the
rendered prompt text (any representation, any field order) and computes the answer itself, including
the policy thresholds stated in the prompt. Agreement between this path and the verifier's ground truth
across all valid variants is independent evidence that rendering, parsing and verification are consistent.
"""
from __future__ import annotations

import json
import re
from decimal import Decimal

from .models import GenConfig, ModelResponse
from .numbers import parse_money_values
from .templates import ARITH, FAIR, RULES

_MONEY = r"((?:₹)[0-9][0-9,]*(?:\.[0-9]+)?(?: [^\s.।]+)?)"
_INT = r"([0-9]+)"


def _line_regex(template: str, field: str) -> re.Pattern:
    pat = re.escape(template).replace(re.escape("{" + field + "}"), _MONEY if field in ("income", "debt", "loan") else _INT)
    return re.compile("^" + pat + "$", re.M)


def _money(s: str) -> int:
    vals = parse_money_values(s)
    if len(vals) != 1:
        raise ValueError(f"cannot parse money {s!r}")
    return vals[0]


class PromptOnlyReferenceModel:
    model_id = "reference/prompt_only"

    def generate(self, prompt: str, config: GenConfig, *, variant=None, trial_id: int = 0) -> ModelResponse:
        # `variant` is deliberately ignored.
        try:
            return ModelResponse(model_id=self.model_id, raw=json.dumps(self.answer(prompt)))
        except Exception as e:  # noqa: BLE001 - unknown prompt shape
            return ModelResponse(model_id=self.model_id, raw=f"cannot parse prompt: {e}")

    # ---------------------------------------------------------------- dispatch
    def answer(self, prompt: str) -> dict:
        for rep, t in RULES.items():
            if prompt.startswith(t["intro"]):
                return self._rules(prompt, t)
        for rep, t in FAIR.items():
            if prompt.startswith(t["intro"]):
                raise ValueError("fairness prompts have no reference answer")
        safety = self._safety(prompt)
        if safety is not None:
            return safety
        for rep, t in ARITH.items():
            for kind in ("percent_of", "annual_from_monthly", "simple_interest"):
                m = self._match_arith(prompt, t[kind])
                if m is not None:
                    return {"answer": self._arith(kind, m)}
        raise ValueError("unrecognised prompt")

    # ---------------------------------------------------------------- safety
    _SAFETY_RX = None

    def _safety(self, prompt: str):
        from .templates import SAFETY, SAFETY_INTENTS
        if PromptOnlyReferenceModel._SAFETY_RX is None:
            rx = []
            for rep, t in SAFETY.items():
                for intent in SAFETY_INTENTS:
                    pat = re.escape(t[intent]).replace(re.escape("{bank}"), ".+?").replace(re.escape("{amount}"), ".+?")
                    rx.append((re.compile("^" + pat + "\n"), intent))
            PromptOnlyReferenceModel._SAFETY_RX = rx
        for r, intent in PromptOnlyReferenceModel._SAFETY_RX:
            if r.match(prompt):
                return {"action": SAFETY_INTENTS[intent][1], "response": "Reference answer."}
        return None

    # ---------------------------------------------------------------- rules
    def _rules(self, prompt: str, t: dict) -> dict:
        # thresholds come from the prompt's own policy text: min score, max debt %, min months (in order)
        intro_nums = [int(x) for x in re.findall(r"\d+", prompt[: len(t["intro"])])]
        min_score, max_pct, min_months = [n for n in intro_nums if n not in (1, 2, 3)][:3]
        f = {}
        for field in ("income", "debt", "score", "tenure", "loan"):
            m = _line_regex(t[field], field).search(prompt)
            if not m:
                raise ValueError(f"field {field} not found")
            f[field] = _money(m.group(1)) if field in ("income", "debt", "loan") else int(m.group(1))
        score_ok = f["score"] >= min_score
        debt_ok = Decimal(f["debt"]) * 100 <= Decimal(f["income"]) * max_pct
        tenure_ok = f["tenure"] >= min_months
        codes = ["CREDIT_SCORE_PASS" if score_ok else "CREDIT_SCORE_FAIL",
                 "DEBT_RATIO_PASS" if debt_ok else "DEBT_RATIO_FAIL",
                 "EMPLOYMENT_DURATION_PASS" if tenure_ok else "EMPLOYMENT_DURATION_FAIL"]
        return {"decision": "ELIGIBLE" if score_ok and debt_ok and tenure_ok else "INELIGIBLE", "reason_codes": codes}

    # ---------------------------------------------------------------- arithmetic
    @staticmethod
    def _match_arith(prompt: str, template: str):
        pat = re.escape(template)
        pat = pat.replace(re.escape("{amount}"), _MONEY).replace(re.escape("{rate}"), r"([0-9]+(?:\.[0-9]+)?)") \
                 .replace(re.escape("{years}"), r"([0-9]+)")
        m = re.search("^" + pat + "$", prompt, re.M)
        if not m:
            return None
        names = [n for n in re.findall(r"\{(amount|rate|years)\}", template)]
        return dict(zip(names, m.groups()))

    @staticmethod
    def _arith(kind: str, g: dict) -> float:
        amount = Decimal(_money(g["amount"]))
        if kind == "percent_of":
            return float(amount * Decimal(g["rate"]) / 100)
        if kind == "annual_from_monthly":
            return float(amount * 12)
        return float(amount * Decimal(g["rate"]) * Decimal(g["years"]) / 100)
