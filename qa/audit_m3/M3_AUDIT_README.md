# Pratibimb independent M3 audit
Source: Pratibimb-main(2).zip, archive commit comment 27f923268742ef5a315f34dfb403197db08e13b0.
No source code or human review records were changed. No actual provider calls, credential usage, or real-model findings. All tests used synthetic data, injected fake adapters or simulated HTTP transport.

## Reproduce
From a clean extracted project root, install requirements, run pytest -q, then set PYTHONPATH to the project directory and run audit_m3.py (stored separately in this archive). On Windows PowerShell:
```powershell
pip install -r requirements.txt
pytest -q
$env:PYTHONPATH = (Get-Location).Path
python path\to\audit_m3.py
python qa/audit_m2/reference_loop.py
```
The audit script writes its JSON summary beside itself and prints case-by-case results. It creates isolated temporary databases. PASS means the independent test expectation held; FAIL means an unmet test expectation, not necessarily a distinct defect; some expectations express conservative research or product requirements rather than violations of the current algorithm specification. The positive-control adapter intentionally derives faults from hidden variant metadata. Results do not estimate model bias or accuracy.

## Results
Existing suite 247 passed. Independent M3 audit 31 checks, 8 pass, 23 unmet (9 critical, 11 high, 3 medium checks; several overlapping root causes).
Independent numerical checks: 250 BH families, 240 exact sign-flip vectors, 200 paired holdout designs, zero mismatches.
Reference-model regression: 200 seeds, 30,000 prompt-only verifications, zero wrong.
Earlier M2.1 audit loop: 100 randomized retry storms, 448 simulated attempts, zero cap overruns; 256 missing-cell masks, 512 mask/axis combinations, zero coverage violations. The old 24-probe script reported 21/24; its two smoke-cache setup checks have a fixture error (duplicate retry kwarg), and its cache race fixture deliberately waits for two HTTP calls even though the new runner coalesces them. These are not counted as new product failures. See m21_regression.log.

## Fix order
P0 — block confirmation and certificate publication when smoke, incomplete, API errors, or unresolved/unapproved version substitution; check cached answers and all stages including replay; ensure confirmation has one immutable plan/seed, config and dataset hash before responses exist; preserve registered candidates/test count; don't silently reuse pre-existing holdout data, lock registration atomically; verify complete certificates (both datasets/results, hashes, model metadata, examples, adjusted stats and verdict); return appropriate exit codes.
P1 — implement repeated-trial estimands consistently in both stages, decisions and refusal/missingness as outcomes separate from score, meaningful uncertainty and sensitivity analyses; use calibrated practical-effect annotations rather than conflating magnitude with statistical significance; match examples to exact registered contrasts and direction; repair scenario generator scaling and dry-run total-call budget.
Before real benchmark: five arithmetic templates have outdated signoff hashes; have a fluent human review the current version and sign off; verify name pools as proxy attributes only, not proven religion/gender; run small live smoke test after safety fixes and no confirmation. Keep English JSON output limitation explicit.
 
## Evidence contents
audit_m3_results.json and audit_m3.log contain exact observations. examples/ includes selected synthetic certificates and outputs, not actual LLM findings. Certificate cache paths in example JSON refer to the original temporary run; the audit script builds fresh copies and executes replay locally. No APIs were called. 
