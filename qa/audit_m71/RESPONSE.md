# M7.2 response to the M7.1 release audit

All 20 red Python cases and all 5 UI concerns were reproduced, then fixed. Auditor suite now: 97/97 Python,
12/12 headless UI. The red tests are kept here as regression checks (run with `PYTHONPATH=.:qa/audit_m71`).

1. Evidence shown to judges: every displayed table (boundary and fixes) is checked against its registration
   (regenerated design hash, one trial, exactly one served version, full discovery manifest) on ONE frozen snapshot,
   even for runs with no certificate. Any mismatch withholds that table with the reason listed; never shown as zero.
2. Proof pages: a page is linked only if it equals the rendering of its verified JSON (fingerprint and demo). Out of
   date pages: `python -m pratibimb.rerender --certs evidence/certificates --write` rebuilds them from the JSON.
3. Free-question stance: scored only from one FINAL: YES/NO alone on the last line of a completed reply (read from
   the full reply), or a reply opening with a bare yes/no word and no opposite word. Errors (even after partial
   text) and any provider flag are never scored.
4. Stale results: editing the applicant or rerunning clears old results before validation. "Cannot compare models"
   when fewer than two models answered the same language clearly.
5. Model comparison: one entry per registration ID; the boundary design is chosen by distinct model versions, not by
   number of runs. No registered served version means no answers. Missing certificates or no verified finding shows
   "Evidence unavailable", not zero.
Counts: the header now splits rule failures, language differences, fix effects and robustness controls.
