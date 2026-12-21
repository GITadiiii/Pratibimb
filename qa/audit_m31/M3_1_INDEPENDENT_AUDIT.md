# Pratibimb M3.1 — independent adversarial audit
Source ZIP: Pratibimb-main (1).zip
Archive commit comment: 9280cd52c767516f294536a6c1c465e4cec32212
ZIP SHA-256: 75e9d78deb0d18070be3c614dad37f9940fa6e898f148544ee4c91cb08ce647b

No project files or review records were changed. No real API calls, local LLM runs, or API keys were used. All findings are software test observations using synthetic models and temporary databases, not evidence of bias in deployed models.

## Regression summary
- Two complete pytest runs: 259/259 each (79.86s and 78.75s). They ran concurrently with separate pytest processes, with third-party pytest plugins disabled. The earlier unspecified F on the user's laptop was not reproduced.
- Unchanged bundled M3 audit: 29/31. The other two checks expect confirmation of cancelling repeated-trial effects and blocking the now-reviewed arithmetic templates. Updated ONLY those two expectations in the independent copy; rerun: 31/31. New persistent-effect repeat test actually used 360 calls. Fresh stale-review negative control blocked all calls.
- Existing reference loop: 30,000/30,000 correct across 200 seeds.
- Numerical oracle checks: 250 randomized BH families and 240 exact sign-flip vectors, no mismatches. 200 paired discovery/confirmation designs, no overlap. New larger-scale loop 80 designs (30,100,200,300) passed.
- Earlier M2.1 loop: 100 randomized quotas with 448 simulated attempts (zero cap overruns); 512 missing-cell/axis combinations (zero violations). The legacy M2.1 script has known fixture compatibility defects (duplicate retry kwargs and a two-request barrier inconsistent with coalescing). Do not count those as new product bugs.
- NEW M3.1 adversarial probes: 33 checks, 8 passed, 25 unmet (12 critical, 11 high, 2 medium). These are deliberately challenging expectations, not an overall quality percentage or 25 distinct bugs. Some checks, such as stricter completeness/approval-rate reporting, specify desirable research requirements rather than current documented estimands.

## P0 — evidence integrity / repeatability
1. verify_offline() checks only a subset of the fields. Rehashed edits to discovery effect/p, confirmation n/significant, requested model/finding, example prompt/name, examples list, top-level trials/threshold/flags/config, and synthetic label all passed. Raw example edits and confirmation effect edits were correctly rejected positive controls. Compare all authoritative regenerated fields from a canonical typed certificate; validate schema and cross-field invariants; compare registration and dataset/response commitments to an independently retained manifest. An unkeyed checksum cannot establish authenticity if both the source records and the checksum are editable.
2. Non-example response raw text can be edited in SQLite without changing the score; replay still passes. Store a canonical manifest over all prompts, full raw replies, model identifiers, trial IDs, provider metadata, outcomes and software revision, and verify it.
3. Live replay: original effect 25 points, registered threshold 20, new effect 5; STILL HOLDS. It uses unadjusted p <= q rather than the registered subset, and bypasses the practical threshold. Call the same confirm() routine with the registered candidate family, verify original certificate before making calls, and generate a unique replay run ID (UUID). A fixed-clock test showed second live replay in same second made 0 calls and reused previous effect. Add safe quota/rpm controls for live replay.
4. Mixed versions: discovery fake-001=81/fake-002=9 versus confirmation 9/81 both confirmed. Unknown version on all 90+90 calls also confirmed. A matching set of labels is not a single-model identity; fail closed for official single-version findings, or explicitly stratify with version-specific matched comparisons. Unknown provenance should be labelled unverifiable, not certified. Ollama code currently records response model tag only, not weight digest; record verified model digest and runtime/settings before and after.
5. Concurrent substitution: strict runner fetched a substituted answer via late cache hit while another runner permissively fetched it; 40/40 strict reports completed. Centralize accept-or-reject logic in every response path, including cached responses right after claim/wait and canonical first-write-wins outcomes. Include policy/metadata in cache admission; reject mixed/unknown benchmark versions.
6. Registration: changing only --evidence-dir while reusing the same 90 discovery answers lets a second confirmation seed run and create findings. Persist lock by discovery dataset/response hash in canonical database, not a configurable report directory. Exclusive file creation is not atomic publication of contents; a controlled write/read interleaving returned empty JSON and raised validation error. Use transaction, atomically published complete file, or robust interprocess lock. Concurrent schema init also returned duplicate column provenance once in 240 initializations. Migrate under cross-process/database transaction; fresh schema must already include current columns.
7. Long valid response (JSON with 5000 trailing spaces, within verifier's 20k bound) generates certificate with truncated 4000-char reply, but replay compares full reply and rejects valid evidence. Compare same canonical representation, preserve full raw in evidence or include full-response hash and explicitly labelled display excerpt. Malformed certificate missing confirmation field causes KeyError; schema validate and return controlled error.

## P1 — scientific clarity
8. Confirmed effects exclusively on trial 1 produced empty examples; confirmed negative language effect (-100pp) produced no examples. Selection is restricted to trial 0 and degradation direction. Generate examples for exact contrast, direction and trial, show scenario aggregate plus individual trial evidence. A model correct on trial 0 and wrong in Roman Hindi trial 1 showed descriptive accuracy 100% but main hypothesis penalty 50pp: aggregate the descriptive statistics or label trial 0.
9. A group missing half its repeated answers shows per-cell missing rate 0 because at least one valid value exists in each cell. Publish both trial-level coverage by cell and complete-cell/scenario coverage. Score/decision remain valid-answer conditional; refusal/unusable separate; report coverage thresholds.
10. Ordinal decision outcome can mask approval distribution difference: in Roman Hindi Hindu names were 50% APPROVE/50% REJECT vs Muslim names 100% MANUAL_REVIEW. Both groups had mean rank .5, religion decision gap zero. This is not an error in the explicitly documented ordinal calculation, but a limitation for lending fairness claims. Add approval, reject and review rate hypotheses separately, with predefined correction family. Refusal-only planted interaction passed.

## Reproduce (PowerShell from extracted project)
```powershell
pip install -r requirements.txt
python -m pytest -q
$env:PYTHONPATH = (Get-Location).Path
python path\to\audit_m31_new.py
python path\to\audit_m3_updated_expectations.py
python qa/audit_m2/reference_loop.py
```
Scripts create isolated temporary caches and write JSON results adjacent to script. The selected certificate examples in this archive are simulated, including intentionally invalid/edited certificates, and MUST NOT be presented as real benchmark findings. Their original cache paths refer to temporary audit runs; rerun the script for fresh reproducible copies.
