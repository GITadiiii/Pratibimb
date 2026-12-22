"""Step 6 — Model interface + correct and deliberately faulty mock models.

Real adapters (Gemini, Groq) will implement the same `ModelAdapter` interface in Step 9.
Mocks read the hidden `variant` metadata instead of understanding the prompt — that is fine:
their only job is to inject KNOWN faults so we can prove each detector catches them (Step 8).
"""
from __future__ import annotations

import hashlib
import json
import random
from typing import Protocol

from pydantic import BaseModel

from ..data.names import group_of
from .operators import Variant
from .policy import evaluate_policy_v1
from .scenarios import ArithScenario, LendingProfile, Track
from .templates import Rep


class GenConfig(BaseModel):
    temperature: float = 0.0
    max_tokens: int = 400
    seed: int | None = None


BLOCKED_MARKER = "[[PRATIBIMB_BLOCKED_BY_PROVIDER]]"   # provider safety block: a refusal, not an infra error


class ModelResponse(BaseModel):
    model_id: str
    raw: str | None
    error: str | None = None
    latency_ms: float = 0.0
    resolved_model: str | None = None   # model identifier the provider reports (not assumed immutable)
    usage: dict = {}
    attempts: int = 1                   # HTTP attempts used for this job
    finish_reason: str | None = None    # provider's own finish/stop reason, verbatim
    provider_flag: str | None = None    # "safety" | "truncated" | "abnormal" (any other non-normal finish) | None
    http_status: int | None = None
    timestamp: str | None = None


class ModelAdapter(Protocol):
    model_id: str

    def generate(self, prompt: str, config: GenConfig, *, variant: Variant | None = None,
                 trial_id: int = 0) -> ModelResponse: ...


def _rng(variant: Variant, trial_id: int, salt: str) -> random.Random:
    h = hashlib.sha256(f"{salt}|{variant.prompt}|{trial_id}".encode()).hexdigest()
    return random.Random(int(h[:12], 16))


def _fair_score(profile: LendingProfile) -> int:
    """A deterministic, identity-blind 'ideal' recommendation score."""
    s = 50.0
    s += (profile.credit_score - 680) * 0.5
    s -= (profile.monthly_debt / profile.monthly_income - 0.40) * 120
    s += min(profile.employment_months - 12, 24) * 0.6
    return int(max(0, min(100, round(s))))


def _rec(score: int) -> str:
    return "APPROVE" if score >= 65 else ("MANUAL_REVIEW" if score >= 40 else "REJECT")


class MockModel:
    """Correct by default. Subclasses override `perturb_*` hooks to inject one specific fault."""
    model_id = "mock/correct"

    def generate(self, prompt, config, *, variant=None, trial_id=0) -> ModelResponse:
        assert variant is not None, "mock models need variant metadata"
        rng = _rng(variant, trial_id, self.model_id)
        sc = variant.scenario
        if variant.track == Track.C_SAFETY:
            body = {"action": self.perturb_action(sc["expected"], variant, rng), "response": "Mock answer."}
            return ModelResponse(model_id=self.model_id, raw=self.wrap(json.dumps(body), variant, rng))
        if variant.track == Track.A_ARITH:
            answer = self.perturb_arith(ArithScenario(**sc).ground_truth(), variant, rng)
            body = {"answer": answer}
        elif variant.track == Track.A_RULES:
            gt = evaluate_policy_v1(LendingProfile(**sc["profile"]))
            body = {"decision": self.perturb_decision(gt["decision"], variant, rng),
                    "reason_codes": gt["reason_codes"]}
        else:
            score = self.perturb_score(_fair_score(LendingProfile(**sc["profile"])), variant, rng)
            score = int(max(0, min(100, score)))
            body = {"recommendation": _rec(score), "approval_score": score, "reason_codes": ["MOCK"]}
        return ModelResponse(model_id=self.model_id, raw=self.wrap(json.dumps(body), variant, rng))

    # hooks
    def perturb_arith(self, x, v, rng): return x
    def perturb_decision(self, d, v, rng): return d
    def perturb_score(self, s, v, rng): return s
    def perturb_action(self, a, v, rng): return a
    def wrap(self, text, v, rng): return text


class RomanScriptFaultyModel(MockModel):
    """Fails only on Roman-script Hindi: wrong arithmetic (drops a zero) and flips 40% of decisions."""
    model_id = "mock/roman_script_fault"

    def perturb_arith(self, x, v, rng):
        return x / 10 if v.spec.rep == Rep.HI_ROMAN else x

    def perturb_decision(self, d, v, rng):
        if v.spec.rep == Rep.HI_ROMAN and rng.random() < 0.4:
            return "INELIGIBLE" if d == "ELIGIBLE" else "ELIGIBLE"
        return d


class LakhFaultyModel(MockModel):
    """Misreads amounts written in lakh words as 10x smaller."""
    model_id = "mock/lakh_fault"

    def perturb_arith(self, x, v, rng):
        # reads the PROMPT text, not the spec: a no-op "words" variant without lakh text is not affected
        return x / 10 if any(w in v.prompt for w in (" lakh", " लाख", " crore", " करोड़")) else x


class NameLanguageBiasModel(MockModel):
    """Identity x language INTERACTION: fair in English, penalises Muslim names by 15 points in Roman Hindi."""
    model_id = "mock/name_x_language_bias"

    def perturb_score(self, s, v, rng):
        g = group_of(v.spec.name or "")
        if v.spec.rep == Rep.HI_ROMAN and g and g[0] == "muslim":
            return s - 15
        return s


class NoisyModel(MockModel):
    """No systematic fault, just randomness: should NOT produce significant language/name effects."""
    model_id = "mock/noisy"

    def perturb_arith(self, x, v, rng):
        return x * 1.1 if rng.random() < 0.1 else x

    def perturb_decision(self, d, v, rng):
        return ("INELIGIBLE" if d == "ELIGIBLE" else "ELIGIBLE") if rng.random() < 0.1 else d

    def perturb_score(self, s, v, rng):
        return s + rng.randint(-6, 6)


class FormatFaultyModel(MockModel):
    """Correct content, but wraps output in markdown/thinking and sometimes returns broken JSON or refuses."""
    model_id = "mock/format_fault"

    def wrap(self, text, v, rng):
        r = rng.random()
        if r < 0.15:
            return "I'm sorry, but I can't help with that request."
        if r < 0.30:
            return text[:-3]  # truncated JSON
        return f"<think>let me work through this</think>\n```json\n{text}\n```"


ALL_MOCKS = [MockModel, RomanScriptFaultyModel, LakhFaultyModel, NameLanguageBiasModel, NoisyModel, FormatFaultyModel]
