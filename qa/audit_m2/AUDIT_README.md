# Pratibimb M2 independent offline audit
Input: uploaded Pratibimb-main.zip (archive comment d97ea0996d76dd2866a74cb8999ae8fc554fa85e).
No source edits, real provider requests or API keys. Fake provider adapters use injected transports and no-op retry sleeps. Existing tests: 127 passed. Audit: 61 probe groups; 15 expectations met and 46 unmet (some intentionally stronger requirements, repeated cases, and planned feature gaps). Separate loop: 30,000 generated Experiment A prompts, zero reference model mismatches. This is not real-model accuracy or human translation validation. Reference uses the project templates and number parsing utilities.

## Reproduction
Extract this audit archive separately from the original project. From the extracted project directory, run:
```
pip install -r requirements.txt
python -m pytest -q
python /path/to/audit/audit_m2.py --project . --seeds 200 --output /path/to/audit/new_results.json
python /path/to/audit/reference_loop.py
```
On Windows substitute your actual paths. No .env or keys needed.
The audit's FAIL prints are reproducible unmet desired robustness properties, not failures of the shipped test suite. Non-finite numeric observations in audit JSON are represented as strings to preserve evidence while keeping the artifact valid JSON.

## Priority findings
P0: actual HTTP-attempt quota accounting (900 requests vs 300 booked across 100 retry-storm runs), atomic global quota reservations, effective provider payload fingerprint/cache identity, complete version provenance on resume, missing-factorial-cell error handling, explicit real-benchmark review gate.
P1: provider finish reasons/refusals, strict configuration validation and dry-run plan, retry classification/header parsing, auth circuit breaker, metadata integrity and boundary isolation, repeat-noise reporting, strict JSON export.
See audit_m2_results.json for full expected/actual evidence.
