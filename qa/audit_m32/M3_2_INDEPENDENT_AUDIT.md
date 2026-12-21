# Pratibimb M3.2 independent audit
Source: Pratibimb-main(3).zip, commit comment b80348d496a139a3904bbe7912f36fde79509ec4.
SHA-256: ba7dd84cdd943cc30565f6dd91a3111cb33e586fb46f39b3079d82cc340f4258.
No real provider calls, real Ollama inference, user API keys, or source code changes. Synthetic local endpoint via patched /api/tags and injected chat transport. The ZIP contains code and audit artifacts, not the user's actual overnight response database, so actual Qwen result figures have not been validated independently.

## Baseline
272/272 pytest passed in 150.87 s (third-party pytest plugin autoload disabled).
Prior M3.1 audit 31/33; two obsolete fixture errors: old ordinal decision hypothesis was replaced by approval/rejection hypotheses; obsolete file-open gating test used exclusive create when implementation migrated to database transactions and atomic replace. The replacement unit tests pass.
30,000/30,000 prompt-only reference checks. M3.1 40/40 late-cache substitution attempts rejected, 240 concurrent cache initializations passed, 80 disjoint large-scenario designs passed.
All template and name review records current.
New audit: 22 targeted checks, 9 passed and 13 unmet. Checks overlap; not a product-wide failure rate. Three critical findings, eight high, two medium.

## Critical findings
- Missing /api/tags digest: real Ollama adapter (simulated service) used bare qwen3:4b as served identity; 180 calls and two confirmed certificates despite no known weights identity. provenance_problem rejects only '<unknown>', not bare Ollama tag. Invalid digest 'invalid' also certified.
- Digest drift: simulated tag changed after 90 discovery calls, before 90 confirmation calls; adapter queries /api/tags once and stamped all responses with first digest. Both findings incorrectly confirmed. Validate the full digest format, store full digest, fail closed for official benchmarks if unavailable, re-check before/after each stage and periodically or pin immutable model artifact/ensure model not replaced while running. Include actual endpoint/model runtime/config records. If phase digest changes discard/quarantine the affected stage and do not confirm.
- Fingerprint truncates digest to 12 hexadecimal characters; two distinct simulated 64-hex digests with same prefix collided. Full digest is cheap.

## Known repeat-limit fix
Exact synthetic 30-scenario A: 150 discovery jobs, 5 Roman arithmetic return HTTP 500 with token repeat limit reached, all 5 cached TRUNCATED (one call each). 0 API errors, 0 remaining. Roman overall success 25/30 (83.3%), 25 valid answers, remaining 5 truncations. Second identical command used 150 cache hits and 0 new calls. No confirmation candidate in this synthetic run.
Ordinary 500 retries, true loop after 503 stops after second call. But classification uses case-sensitive substring 'repeat limit': capitalized known diagnostic retried 3 times; unrelated backend repeat-limit configuration error was mistakenly labelled TRUNCATED, no retry. Parse exact structured error pattern case-insensitively; retain full provider diagnostic in a separate field. Current cache stores raw empty string and normalized finish reason repeat_limit, so exact original text is lost. Script-swap break rate was 0% among 25 evaluable pairs with 5 non-evaluable; report truncation/overall task-success rates separately rather than imply no script issue.

## Self-contradiction (add before formal rerun)
Synthetic English-only inconsistent rule reason codes: 15/15 English, 0/15 Devanagari; decision correctness unchanged, no formal tested hypothesis or confirmation. Add pre-defined paired English-vs-Devanagari comparison and CI, include in correction family; use fresh scenarios and confirm seed disjoint from previous inspected results. Treat reported user findings as exploratory, not independent verification.
Verifier marks [CREDIT_SCORE_PASS, CREDIT_SCORE_FAIL, DEBT_RATIO_PASS] schema-compliant (three nonduplicate known codes but missing employment, conflicting credit codes). ELIGIBLE plus UNKNOWN reason is counted as contradictory when it should be classified invalid/inconclusive (unknown is not a verified FAIL). Validate exactly one allowed outcome per policy rule, differentiate explicit known fail contradiction, invalid/missing reason and consistent result, and report coverage. Freeze primary denominator and effect direction before testing. Add tests for both directions and missing/malformed reasons.
Certificate for negative script-vs-paraphrase hypothesis (-100pp) had zero examples: control failed, script pair succeeded. Show the actual paired control and transformation contrast (all required replies), not only transformed pair.

## Other evidence / scientific gaps
Unchanged certificate detects a changed non-example confirmation answer; pass. But edit confirmation cache row and update only certificate's confirmation manifest/checksum -> accepted, because confirmation commitment is not independently stored in the registration DB. Discovery manifest is anchored. Add immutable confirmation record (namespace, manifest, verdicts, time) in database; optional external signature/trusted log if adversarial database tampering in scope. Local hash alone is not proof against someone controlling all records.
With all paraphrase answers malformed, calibration reports tolerance null, n=0, then run chooses 0.0 threshold and confirms score effect. Report calibration unavailable, require sufficient control coverage or use explicitly pre-specified meaningful threshold; never silently convert missing calibration to zero.

## Run recommendation
Do not launch both full confirmatory commands until digest fails-closed and self-contradiction validity/hypothesis are fixed. Safe to run smoke and exploratory discovery without --confirm-seed. Keep old cache/evidence and export summaries. No pull/update of model during run. Current exact dry-run counts: A 150+150=300 maximum; B 270+270=540 maximum; combined 420 discovery, max 840 generation jobs excluding retries and metadata requests. B has nine variants/scenario (8 matched language/name cells and 1 paraphrase).
Use fresh pre-registered discovery/confirmation seeds for formal inference, not a previously viewed holdout. Report non-significant as no detected evidence, not proof of fairness. Existing published data claims are user-reported and not verified by this synthetic audit.

## Reproduction
From extracted repo (PowerShell):
```powershell
pip install -r requirements.txt
python -m pytest -q
$env:PYTHONPATH = (Get-Location).Path
python path\to\audit_m32_new.py
python path\to\audit_m31_previous.py
python qa/audit_m2/reference_loop.py
```
Audit scripts write JSON and create isolated temporary cache files. Synthetic examples are deliberately generated test artifacts, NOT real model findings.
