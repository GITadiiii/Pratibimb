# Independent Pratibimb M3.4 release audit

Input ZIP: Pratibimb-main(4).zip; archive commit a98690ce172beb83a2d0d885be1ce97eb2eaeed3.
SHA-256: 0b43a6898633fc15c409988c71ede63e305545d0981a2e8303258977658c1272.
No project source modified. All provider calls in probes were simulated, not real Qwen API calls.

## Verified
- Complete suite: 282 passed (170.75 s), one pytest deprecation warning from the installed AnyIO plugin.
- Previous M3.2 audit: 22/22.
- Prompt-only reference loop: 30,000 prompts / 200 seeds, zero wrong.
- New exploratory checks: 10/12, two failures. Further startup and control-threshold end-to-end probes in edge.log.
- Rules-only experiment, 60 profiles per stage, seeds 31 and 3031: 300 prompts each, all A_RULES; 240 metamorphic pairs each. No overlap within or against checked A/B seed 7/1007 and 21/2021 designs. Review markers verified, not independently translated.
- 600 synthetic responses: planted English decision and contradiction gaps detected; all 8 issued certificates replay. Correct reference run: 300 calls, no candidate. Completed rerun: zero calls. Interrupted confirmation: 15/60 held-out saved, resumed with exactly 45 calls; all 4 certificates replayed.
- Old M3.3-generated synthetic certificates: 5/5 replay exactly under M3.4 (actual user-laptop files not supplied).
- Fixed paraphrase threshold: heterogeneous mock shifts of 10 and 50 points generate mean 18, tolerance 50; v2 certificate confirmed with fixed threshold 5 and replays.
- Changed reasoning label tampering detected even after hash recalculation.

## Findings
HIGH: first /api/tags read can fail (None) when fingerprint is constructed, then generate() repins successfully. Discovery is stored under null-digest fingerprint, confirmation under actual digest fingerprint. Full probe: 120 mock chat calls, 4 CONFIRMED certificates, 4/4 replay FAIL ("saved answers missing: discovery 0, confirmation 60"). Fix: in strict benchmark refuse or retry metadata BEFORE creating cache fingerprint or collecting answers; never repin silently; freeze same fingerprint for both stages; assert fingerprint and manifest consistency before issuing any certificate. Test initial None -> valid, invalid -> valid, and stable digest. No need to rerun the whole audit.
MEDIUM: digest swap rejected correctly, but runner writes response with #weights-changed-during-answer before rejection. When original digest restored, same command sees the poisoned cached answer and stops with zero calls. Fix: quarantine in errors table before cache.put; retry only rejected/unverifiable entries without discarding valid cached answers or old evidence. Existing contaminated cache needs explicit repair of only rejected entries after backing up.
METHOD LIMITATION: invalid reason codes are excluded from contradiction-rate pairs. If every Devanagari answer has invalid reason codes, the corresponding contradiction hypothesis disappears. This is not a false contradiction, but can hide an important failure and reduce effective sample. Report matched denominators and invalid/missing reason rates per language. Add paired reason-validity hypothesis prospectively in a versioned design if desired; don't retroactively change locked experiments.

## Reproduction
Extract this audit beside M3.4 Pratibimb-main. Run from Pratibimb-main, after pip install -r requirements.txt:
  python -m pytest -q
  PYTHONPATH=. python ../audit_m32_previous.py
  PYTHONPATH=. python ../audit_m34.py
  PYTHONPATH=. python ../audit_m34_resume.py
  PYTHONPATH=. python ../audit_m34_edge.py
PowerShell: instead use $env:PYTHONPATH=(Get-Location).Path before running scripts.
Use fresh audit output directories when rerunning scripts (delete only the dedicated synthetic audit directories, never user's runs/cache.sqlite or evidence).
Legacy test: from previous M3.3 project root, run legacy_generate.py via PYTHONPATH=. and replay generated legacy certificates under M3.4 with --cache pointing to legacy/<a or b>/cache.sqlite.
All these tests use isolated synthetic data, not user results.

## Recommendation
Smoke now, then fix initial-digest fail-closed behavior before spending up to 600 real generations; also fix failed-answer quarantine if possible. Do not change planned seed 31/3031 or thresholds after seeing results. Run with concurrency 1, same model digest, no updates. Recheck full digest and replay every new certificate. Report null results honestly. No sample size guarantees.
