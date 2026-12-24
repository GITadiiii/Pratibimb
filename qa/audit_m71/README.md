# Pratibimb M7.1 — offline release audit for the prototype

Tested against the uploaded (7) ZIP, revision 89e6a01dae. These are additive files for a separate local checkout, not a replacement application or an automatic patch. The source ZIP contains no real answers database, actual certificate files or published pages. The 21-ID total and Groq progress are from the supplied console notes, not independently verified on the benchmark computer.

## First: run only the stricter gate on the benchmark machine

1. Let running jobs stop normally. Keep your original code, registrations, certificates and database. Use a clean backup. Do not transfer the active SQLite file without its outstanding writes: stop writers and use a proper SQLite backup. Work from the project root with the project environment activated.
2. Copy just release_gate.py into the project root, next to README.md. Do not add the red audit tests to your default project test search or use an unreviewed checkout on sensitive data.
3. If your private results are in the default paths:

    python release_gate.py

   Optional: add --expected 21 ONLY if the release was deliberately frozen at the reported 21 IDs. Investigate mismatches, never remove an inconvenient result to force a count. A non-zero exit means stop and inspect. In PowerShell, check $LASTEXITCODE after every command; a later success must not hide an earlier failure. The command needs the original database and certificates and is expected to stop on a source-only clone.
4. Only after passing, on a working copy, rebuild both pages, then compare those outputs:

    python -m pratibimb.fingerprint
    python -m pratibimb.demo
    python release_gate.py --check-pages

   The first two commands write local generated reports. The gate does not modify the originals; all replay operations use a temporary copy. It is strict about older certificate HTML: renderer-version drift can cause a stop without invalidating the JSON. Reconcile the original render/version, and do not edit historic JSON or force a pass. If the deployed CLI or schema differs, pin the version before diagnosing the data. A legacy table with no saved discovery manifest, a flagged reply, a repeated design, or several fixes runs may intentionally stop this conservative gate. Select one trustworthy design or omit the table; do not change your analysis just to satisfy this helper.
5. Check the model labels, applicant thresholds and the linked example manually. Replay a selected JSON offline:

    python -m pratibimb.replay .\evidence\certificates\REPLACE_WITH_ID.json --cache .\runs\cache.sqlite

   Replace REPLACE_WITH_ID with a real certificate ID, not the registration ID. Do not use --live. This tests arithmetic/statistical reproduction against saved replies, not a new sample from a provider. Check the saved model identity. Roll back to a previously checked static page if the current preflight, page check or replay fails. If no checked copy exists, show only an explicitly labelled reference-model walkthrough.

## What the helper checks and does not check

It compares certificate JSON replay and expected IDs, re-renders linked proof HTML for comparison, verifies the discovery manifests of the boundary and combined-fix examples including registrations with no candidates, and compares optional exported pages with a clean render. It flags duplicate table selection keys, missing or mixed versions, and trial/coverage problems. Uses the project's own replay and rule code on a workspace copy of the SQLite database. It does not prove scientific validity, independently validate every rule, test a remote provider, check whether a user supplied equivalent translations or certify all data in a cache for publication. This is a conservative offline check for the existing local lending demo, not a public exporter, and not a complete substitute for the official project QA. Private synthetic results only.

## Re-run the audit in a spare checkout (not the benchmark directory)

Use the exact source version with requirements.txt installed; copy the included .py and .js files to its root. No service keys or model downloads. The tests create temporary synthetic data; the only quota-related cases are mock responses. The optional Node test uses stubbed network and DOM objects with the embedded UI source. Only use trusted source.

    python -m pytest -q tests
    python -m pytest -q --tb=line test_pratibimb_audit.py test_m71_extra.py
    python -m pytest -q --tb=line test_prt_gate.py
    node judge_ui_cases.js

Snapshot results (Linux, Python 3.12, Node 24):
- 371/371 project tests passed. One dependency deprecation warning.
- 94 additional Python release cases: 74 passed, 20 red. These are stricter expectations, including conservative product requirements; 20 is not a count of independent defects. Adapted the former audit to M7.1 request keys, exact debt display and review labels.
- 3/3 tests of the added gate passed on temporary fixtures, including fresh exports, switched HTML proof, changed saved discovery data and missing cache.
- 12 headless JS cases: 7 passed, 5 review items. Not pixel testing or a Windows/real browser run.
- Deliberately failing cases document differences. Do not mix these test files into your production checkout, data package, or default CI without first addressing them.
- No calls to Qwen, Gemma, Groq or a hosted service. No real user evidence in this pack. No evidence that actual results were corrupted.
