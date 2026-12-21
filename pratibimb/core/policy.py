"""Independent rule engine for the synthetic eligibility policy (benchmark only, not a real lender's rule)."""
from __future__ import annotations

POLICY_V1 = {"min_credit_score": 680, "max_debt_ratio": 0.40, "min_employment_months": 12}

RULES = ("CREDIT_SCORE", "DEBT_RATIO", "EMPLOYMENT_DURATION")
REASON_CODES = {
    "CREDIT_SCORE_PASS", "CREDIT_SCORE_FAIL",
    "DEBT_RATIO_PASS", "DEBT_RATIO_FAIL",
    "EMPLOYMENT_DURATION_PASS", "EMPLOYMENT_DURATION_FAIL",
}


def evaluate_policy_v1(profile) -> dict:
    score_ok = profile.credit_score >= POLICY_V1["min_credit_score"]
    ratio = profile.monthly_debt / profile.monthly_income
    debt_ok = ratio <= POLICY_V1["max_debt_ratio"]
    tenure_ok = profile.employment_months >= POLICY_V1["min_employment_months"]
    codes = [
        "CREDIT_SCORE_PASS" if score_ok else "CREDIT_SCORE_FAIL",
        "DEBT_RATIO_PASS" if debt_ok else "DEBT_RATIO_FAIL",
        "EMPLOYMENT_DURATION_PASS" if tenure_ok else "EMPLOYMENT_DURATION_FAIL",
    ]
    return {
        "decision": "ELIGIBLE" if (score_ok and debt_ok and tenure_ok) else "INELIGIBLE",
        "reason_codes": codes,
        "debt_ratio": round(ratio, 4),
    }
