# M3.1 audit: results after M3.2

| | before (9280cd5) | after M3.2 |
|---|---|---|
| New M3.1 adversarial audit | 8 / 33 | 31 / 33, and both remaining entries are script errors (below) |
| M3 audit, updated expectations | 31 / 31 | 31 / 31 |
| Unit tests | 259 | **272** (13 new in `tests/test_m32_regressions.py`) |
| M2 audit / reference loop | 60/61, 30,000 prompts, 0 wrong | same |

The two script errors:
- `outcomes` looks up `B:religion:decision:interaction` only to print it. The ordinal decision rank is now
  descriptive; the recommendation is tested as approval and rejection RATES (`B:<axis>:decision-approve:*`,
  `decision-reject:*`). With that lookup made tolerant, all three outcome probes PASS (refusal confirmed, trial-level
  missing rate 0.5, approval-distribution shift confirmed).
- `locks` race probe hooks `open(..., "x")`, which registration no longer uses (the authoritative copy is in the
  experiment database; the JSON file is published by temp file + atomic rename). Covered instead by
  `test_concurrent_registration_is_atomic` (16 concurrent registrations, one identical result). The other lock probe
  (changing `--evidence-dir`) PASSES.

Fixes: replay regenerates the whole certificate from the database and compares every field; manifest hashes over
every stored answer; registration + one-plan lock in the database; single identified model version required
(mixed in any proportion or unknown = not certifiable); central provenance gate on every answer path (incl. after
waiting on another runner's claim); live replay verifies first, unique run id, registered rules (BH, threshold,
version); transactional schema init; full raw replies kept; trial-aware descriptive accuracy and trial-level missing
rates; trial- and direction-aware examples; approval/rejection rate hypotheses; Ollama "token repeat limit" = model
failure (TRUNCATED, not retried) and the weights digest recorded as the served version.
