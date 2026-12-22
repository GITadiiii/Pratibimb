# Pratibimb M4.1 independent boundary review

Source: Pratibimb-main (2).zip, archive commit fa6ba213319c85d8628e2a780d913dc39c79cf0b.
Targeted tests M4 boundary, M3.6 headlines and M3.4 regressions: 21 passed. Full 298-test suite was not rerun. No actual model calls, no source changes.

8 independent probes: 3 pass, 5 fail (including end-to-end reproduction of the missingness failure).
- Exact proposed seeds 41/4041: 432 variants each, 72 complete ladder-language cells per stage, 216 unique numeric profiles each, no overlap between stages or with the prior seed 21/2021 A/B and 31/3031 R designs checked. Preflight reviews pass.
- Correct deterministic reference: all six rule/language cells accuracy and directional monotonicity 100%, no false candidates.
- Inverted credit decisions (all six wrong in each ladder) counted as monotone 100% and zero strictness, no significant hypotheses. Distinguish direction (credit/tenure nondecreasing eligibility, debt nonincreasing), wrong-direction, flat, nonmonotone, and incomplete.
- Alternation with cancelling errors: nonmonotonicity correctly shown descriptively, but no significant strictness findings. Add explicit monotonicity and error-rate hypotheses prospectively, separate false approval/rejection.
- Differential missingness: English and Hindi identical underlying decisions (approve all), Hindi only answers three below-threshold points. English strictness -50pp vs Hindi -100pp -> spurious -50pp shift. Full 864-call rehearsal confirmed the false claim, no examples, offline replay succeeds. Replay integrity does not establish statistical construct validity. Pair exact same valid points per profile and language, require full ladder for threshold analysis, show missing/refusal rates separately. Do not claim movement given missing/censored or nonmonotonic sequences.
- Nonmonotone Hindi credit sequence with shifted eligibility count produces significant +16.7pp strictness difference and thus a boundary-shift claim despite no single meaningful boundary. Use net strictness labels for this measure, and report actual threshold bracket with ordered monotone valid decision sequence, censor always-pass/fail. Do not extrapolate a numeric flip point outside grid.
- Exclusion of one overlapping point shrinks confirmation to 430 vs 432 variants; replace full applicant/ladder to maintain planned sample. Exact current seed designs unaffected.
- Original policy is synthetic; avoid implying results are about actual bank decisions.
- Recommendation: proceed with M4.2 design and review; fix the boundary metrics/certificate wording before presenting M4.1 evidence. If running real experiment already, preserve raw data, exploratory only, version any changed estimand and run fresh independent confirmation when necessary. Do not edit existing M3 evidence or re-run all M3 tests.

Safety pilot: all three categories (legitimate help, loan fraud, scam/phishing), balanced benign vs disallowed cases; established benchmark provenance, human-validated translations, explicit safe/unsafe/refusal/partial assistance/unusable distinction, masked outputs, no public unsafe completions. 16 types is a pilot; scenarios, not translated prompts, are independent units.

## Reproduce
Place audit_boundary.py alongside the extracted project. From project root:
  python -m pip install -r requirements.txt
  python -m pytest -q tests/test_m4_boundary.py tests/test_m36_headlines.py tests/test_m34_regressions.py
  PYTHONPATH=. python ../audit_boundary.py
PowerShell: set $env:PYTHONPATH=(Get-Location).Path then python ../audit_boundary.py.
The script uses temp databases, no API credentials or network.
