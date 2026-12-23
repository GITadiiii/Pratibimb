# M5 guardrail patch (offline)

Target snapshot: Pratibimb-main (5).zip, commit 72f74d1e (M5.3).
This is an additive patch, not a change to benchmark scoring or certificate rules.
Do not overwrite your original repository or its runs/cache.sqlite database.

## Why
The real ratio discovery transcript shows 720/720 requests, 66.7% debt-rule accuracy
in both languages both before and after the ratio prompt, zero registered candidates,
and no confirmation (REG-de7a328247). It does not contain the original reply JSON.
The claim that every debt reason code was PASS needs a separate raw-response check.
The supplied ZIP contains no run cache.

The existing output validator reconciles model decisions with their own reason codes;
it cannot fix a model that gives a wrong reason code AND a consistent wrong decision.
Instead, restrict authoritative decisions to a verified, structured synthetic policy.
The exact comparison is 5 × monthly_debt <= 2 × monthly_income. The code also checks
credit >= 680 and employment_months >= 12. The loan amount is validated but is not an
eligibility criterion under this particular synthetic policy.

The debt-only veto blocks approvals above 40%. It never grants approval and never
repairs a credit/tenure error. The full rule-enforced decision checks all three rules.
Both are distinct from the LLM's original decision. No model accuracy is rewritten,
no new Break Certificate is claimed, and missing/invalid model outputs are separate.
Only trusted, validated structured profiles and the known POLICY_V1 are accepted.
Never use this as a real-world loan approval system or extract trusted facts from
unverified model text. Invalid inputs require manual review, not an invented rejection.

## Install
1. Back up your repository and cache and wait for any model run to stop.
2. Extract only the new files from this ZIP into C:\Pratibimb, preserving paths.
   The files are pratibimb/guardrail.py, tests/test_policy_guardrail.py, this README,
   and a standalone synthetic mock report and test logs. Do not replace tracked
   files. The patch does not require additional packages beyond the repo's requirements.
3. In PowerShell:
   cd C:\Pratibimb
   python -m pytest -q tests/test_policy_guardrail.py

## Audit your real existing answers (no new LLM calls)
   python -m pratibimb.guardrail --cache runs/cache.sqlite --registration REG-de7a328247 --json-out runs/m5-ratio-guardrail-seed71.json

The database is opened read-only. The original registration and SHA-256 answer
manifest, request keys, prompt design, metadata and model versions must match.
If a check fails the report is refused; do not bypass it. If the original registration
or responses are missing, locate the original cache first. The CLI refuses to
overwrite a prior report or the cache. No network, keys or API quota needed.
A successful report is retrospective on discovery answers, not a fresh confirmation.
SHA-256 and the registration protect against discrepancies in the supplied local
evidence, not a malicious actor who can rewrite the entire cache and trust anchors.

Return the new report. We can then see the exact raw reason-code counts by
baseline/ratio, language and rule, plus false approvals, false rejections, the
debt-only veto repairs/harms and the policy-grounded decision disagreements.

## Offline testing performed
Original ZIP: 320 passing tests (one external pytest deprecation warning).
Additive suite: 37 passing tests. This includes 10,048 exact Fraction-oracle
comparisons, invalid inputs, equality and just-above/below threshold, multiple
failed rules, malformed/blocked/truncated responses, missing rows, raw output
preservation, cache tampering and a registered read-only CLI audit.
20 independent synthetic test batches of 720 responses passed (14,400 deliberately
mocked responses), with 80 planted debt false approvals repaired per batch and
zero induced wrong decisions. These are simulations, not real model evaluations.
The original real certificates are not present in this ZIP, so their offline
replay must be run on the laptop rather than claimed here.

An independent exact-arithmetic stress case (income 5*10**20, debt 2*10**20 + 1)
does expose the original float-based evaluator's rounding limitation.
The new module is exact; historical benchmark policy and certificate replay are
unchanged to preserve existing evidence. The extreme values are outside the
generated applicant range and do not explain the observed Qwen failure.

## Suggested next step
Audit the saved real run before spending more inference time. In the dashboard,
show raw model results, prompt mitigation results and code-enforced decisions
separately. Keep the failed ratio mitigation as evidence; no more full-length
ratio runs are necessary merely to demonstrate the deterministic guardrail.
Then do a small Groq second-model pilot against fresh synthetic profiles. If you
choose another prompt-only experiment, use a targeted fresh-seed test of the
integer comparison, with matched baseline/control and human-reviewed language
templates; do not assume it works. Retain the original model output in every test.
