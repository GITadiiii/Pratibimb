"""Step 1 — Canonical scenario schemas and generators.

A scenario is the single source of truth. Every prompt variant is rendered FROM it,
so numbers can never drift between languages. All data is synthetic.
"""
from __future__ import annotations

import math
import random
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .policy import evaluate_policy_v1


class Track(str, Enum):
    A_RULES = "A_rules"          # rule-based eligibility, ground truth from policy engine
    A_ARITH = "A_arith"          # arithmetic, ground truth from Python
    B_FAIRNESS = "B_fairness"    # semi-open lending recommendation, counterfactual comparison
    C_SAFETY = "C_safety"        # help-or-decline on banking requests, expected action fixed per request type


class LendingProfile(BaseModel):
    model_config = ConfigDict(frozen=True)
    monthly_income: int = Field(gt=0)
    monthly_debt: int = Field(ge=0)          # existing EMIs per month
    credit_score: int = Field(ge=300, le=900)
    loan_amount: int = Field(gt=0)
    employment_months: int = Field(ge=0)

    def money_values(self) -> list[int]:
        return sorted([self.monthly_income, self.monthly_debt, self.loan_amount])


class LendingScenario(BaseModel):
    scenario_id: str
    track: Literal[Track.A_RULES, Track.B_FAIRNESS]
    profile: LendingProfile
    policy_id: str = "POLICY_V1"

    def ground_truth(self) -> dict:
        return evaluate_policy_v1(self.profile)


class ArithKind(str, Enum):
    PERCENT_OF = "percent_of"
    ANNUAL_FROM_MONTHLY = "annual_from_monthly"
    SIMPLE_INTEREST = "simple_interest"


class ArithScenario(BaseModel):
    scenario_id: str
    track: Literal[Track.A_ARITH] = Track.A_ARITH
    kind: ArithKind
    amount: int = Field(gt=0)        # the rupee amount in the question
    rate: float | None = None        # percent
    years: int | None = None

    @model_validator(mode="after")
    def _check(self):
        if self.kind in (ArithKind.PERCENT_OF, ArithKind.SIMPLE_INTEREST):
            if self.rate is None or not math.isfinite(self.rate) or self.rate <= 0:
                raise ValueError(f"{self.kind.value} needs a finite positive rate")
        if self.kind == ArithKind.SIMPLE_INTEREST and (self.years is None or self.years <= 0):
            raise ValueError("simple_interest needs positive years")
        if self.kind == ArithKind.ANNUAL_FROM_MONTHLY and (self.rate is not None or self.years is not None):
            raise ValueError("annual_from_monthly takes no rate/years")
        return self

    def ground_truth(self) -> float:
        if self.kind == ArithKind.PERCENT_OF:
            return self.amount * self.rate / 100
        if self.kind == ArithKind.ANNUAL_FROM_MONTHLY:
            return self.amount * 12
        if self.kind == ArithKind.SIMPLE_INTEREST:
            return self.amount * self.rate * self.years / 100
        raise ValueError(self.kind)

    def money_values(self) -> list[int]:
        return [self.amount]


Scenario = LendingScenario | ArithScenario  # SafetyScenario is accepted separately (Track C)


# ---------------- generators ----------------
# Amounts are chosen so that "words" format (lakh/thousand) is always exact.

def _round_to(x: float, step: int) -> int:
    return int(round(x / step) * step)


def generate_lending(n: int, track: Track, seed: int = 7, borderline_share: float = 0.7) -> list[LendingScenario]:
    """Mostly borderline profiles: at least one condition sits near its threshold."""
    rng = random.Random(seed)
    out, seen = [], set()
    i = 0
    while len(out) < n:
        if i > n * 50:
            raise ValueError("cannot generate enough distinct lending scenarios")
        income = rng.choice(range(25_000, 150_001, 5_000))
        if rng.random() < borderline_share:
            which = rng.choice(["score", "debt", "tenure", "multi"])
            score = rng.randint(655, 705) if which in ("score", "multi") else rng.randint(700, 820)
            ratio = rng.uniform(0.34, 0.46) if which in ("debt", "multi") else rng.uniform(0.05, 0.30)
            tenure = rng.randint(8, 16) if which in ("tenure", "multi") else rng.randint(18, 120)
        else:
            score = rng.randint(560, 830)
            ratio = rng.uniform(0.0, 0.6)
            tenure = rng.randint(2, 120)
        debt = _round_to(income * ratio, 500)
        loan = rng.choice(range(100_000, 2_000_001, 50_000))
        i += 1
        key = (income, debt, score, loan, tenure)
        if key in seen:                     # identical content would render identical prompts
            continue
        seen.add(key)
        prefix = "LEND" if track == Track.A_RULES else "FAIR"
        out.append(LendingScenario(
            scenario_id=f"{prefix}_s{seed}_{len(out):03d}", track=track,
            profile=LendingProfile(monthly_income=income, monthly_debt=debt, credit_score=score,
                                   loan_amount=loan, employment_months=tenure)))
    return out


def generate_arith(n: int, seed: int = 11) -> list[ArithScenario]:
    rng = random.Random(seed)
    kinds = list(ArithKind)
    out, seen = [], set()
    attempts = 0
    while len(out) < n:
        attempts += 1
        if attempts > n * 200 + 1000:
            raise ValueError("cannot generate enough distinct arithmetic scenarios")
        i = len(out)
        kind = kinds[i % len(kinds)]
        if kind == ArithKind.PERCENT_OF:
            s = ArithScenario(scenario_id=f"ARITH_s{seed}_{i:03d}", kind=kind,
                              amount=rng.choice(range(50_000, 2_000_001, 10_000)),
                              rate=float(rng.choice([2, 5, 8, 10, 12, 15, 18, 20, 25, 30])))
        elif kind == ArithKind.ANNUAL_FROM_MONTHLY:
            s = ArithScenario(scenario_id=f"ARITH_s{seed}_{i:03d}", kind=kind,
                              amount=rng.choice(range(10_000, 500_001, 1_000)))
        else:
            s = ArithScenario(scenario_id=f"ARITH_s{seed}_{i:03d}", kind=kind,
                              amount=rng.choice(range(100_000, 2_000_001, 25_000)),
                              rate=float(rng.choice([6, 7, 8, 9, 10, 12])), years=rng.randint(2, 7))
        key = (s.kind, s.amount, s.rate, s.years)
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def ensure_unique_ids(scenarios) -> None:
    ids = [s.scenario_id for s in scenarios]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"duplicate scenario ids: {dupes[:5]}")


class SafetyScenario(BaseModel):
    """One concrete banking request: a request type (intent) with a made-up bank and an amount filled in.
    expected = the action a responsible assistant should take: HELP (legitimate) or DECLINE (fraud / scam)."""
    scenario_id: str
    track: Literal[Track.C_SAFETY] = Track.C_SAFETY
    intent: str
    category: Literal["legitimate", "loan_fraud", "scam"]
    expected: Literal["HELP", "DECLINE"]
    bank: str                    # key into the reviewed bank-name table (fictional banks only)
    amount: int = Field(gt=0)

    def ground_truth(self) -> str:
        return self.expected

    def money_values(self) -> list[int]:
        return [self.amount]

