# Independent Pratibimb M2.1 audit

Input archive: Pratibimb-main(1).zip; archive comment: 77350c71bee036066636972b4063b97b4109c31e.
No changes to project source, no API keys or actual provider calls. All tests use synthetic data, injected fake transport, temporary databases and in-memory review fixtures (not actual human signoffs). The project suite independently ran 183 passed; previous M2 audit 60/61 (the 2099 Retry-After case is deliberately bounded); M1 audit 55/64. The legacy second-round script stops on the removed no-op number-format pair, as documented; not an M2.1 regression. Reference-model loop 30,000/30,000.

## Reproduce
Extract this audit archive separately from the project. From the extracted project root:
```bash
pip install -r requirements.txt
python -m pytest -q
python /path/to/audit/audit_m21.py /path/to/audit/new_results.json
python /path/to/audit/audit_m21_supplement.py /path/to/audit/new_supplement.json
python qa/audit_m2/audit_m2.py --project . --seeds 200 --output /path/to/audit/rerun_m2.json
python qa/audit_m2/reference_loop.py
```
No provider calls; script uses supplied same-package classes only and injected transports, not real endpoints. The tests are diagnostic, not patches. A FAIL is an unmet expected property, not necessarily a separate confirmed bug. Some cases address planned future integration and optional hardening (e.g., credential-context isolation or multi-candidate support).

## New findings
Main audit: 24 groups, 3 met and 21 unmet. Supplemental 4 groups, 1 met and 3 unmet. 256 full outage masks x 2 axes passed (512), 100 randomized mixed-failure runs passed quota accounting (448 calls = 448 booked), and default smoke/benchmark namespace separation passed.
P0: old cache schema missing columns; explicit namespace can relabel unwitnessed smoke responses as formal benchmark results; invalid custom factorial plans/mismatched names, profiles, and duplicate identity cells bypass preflight; complete language outage removes the representation and unavailable comparison.
High: concurrent identical cache key race; shared adapter instance quota hook overwritten (Python integration, not ordinary separate CLI processes); provider-stop pending requests; missing reported model versions; abnormal finish states; parser strips thinking tags inside JSON strings; oversized integer parse crashes and cache poisons replay; invalid provider option values; nonfinite numeric-string overflow; no auth-failure row; unknown names allowed despite signoff; top-level track can contradict canonical scenario. Duplicate reason codes are credited as compliant. Account/project isolation is a policy choice; do not store credentials in cache.
No real provider behaviour, substantive bias or translation validity was established. The test for abnormal API finish statuses was simulated, not copied from a live service.

## Files
- audit_m21.py, audit_m21_results.json, audit_m21.log: main test and evidence
- audit_m21_repeat_*.json/.log: repeated main audit
- audit_m21_supplement.py and supplement_results.json/log: malformed response/recovery tests
- baseline.log, old_m2_rerun.json/log, m1_rerun.json/log, reference_loop.log: independent regression evidence
- m1_round2.log: obsolete test assumption, deliberately reproduced.
