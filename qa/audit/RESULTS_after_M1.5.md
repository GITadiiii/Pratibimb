# Audit rerun after M1.5 hardening

Scripts in this folder were rerun unchanged against the hardened code (Python 3.13, 100 seeds).

| Check | Before | After |
|---|---|---|
| Audit probes meeting expectation | 14 / 64 | 53 / 64 |
| Injected semantic mutations escaping validation | 4,000 / 4,000 | **0 / 4,000** |
| Money render/parse round-trips | 60,000 pass | 60,000 pass |
| Audit regression tests (tests/test_audit_regressions.py) | 32 xfail | all pass, 0 xfail |
| Prompt-only reference vs ground truth | n/a | 9,000 / 9,000 agree |

## The 11 remaining probe "FAIL"s, reviewed one by one
- 3 are correct rejections reported as FAIL by the probe harness (ValidationError on zero income,
  missing rate, negative amount); the audit README notes expected exceptions should count as rejections.
- `1e3`: scientific notation is now rejected (None) by contract, the probe expected 1000.
- 3 reason-code probes: decision correctness, reason-code correctness and schema compliance are
  reported as separate fields (`correct`, `reasons_correct`, `schema_compliant`) as the audit recommended;
  the probe reads only the combined flag.
- recovery and wrong->different-wrong: reported as `transition` and `disagreement`; `violated` means
  degradation by design.
- repeated scores with constant decision: score variance is reported by `repeat_metrics()['mean_score_sd']`;
  the probe reads decision consistency only.
- JSON array reply was a real bug: fixed in this milestone (test_non_object_reply_rejected).

`audit_round2.py` stops at its first probe because the no-op NUMBER_FORMAT pair it looks for is no longer
generated (the fix for §14).

## Still open (by design, for M3)
Null simulation: 6/100 noisy runs give an interaction CI excluding 0, as expected for 95% intervals.
Multiple-comparison correction and held-out confirmation are M3 deliverables.
