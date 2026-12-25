# Judge rehearsal • Pratibimb
This is a portability repair of the supplied source snapshot. It includes no new model responses.
Extract everything first. The HTML pages are saved results, not new calls. Run commands from the project root.

## A one-minute demonstration without a network
1. Open `results/demo/index.html`. In the failure comparison, select the first applicant and the debt rule.
   Compare 40% with 41%. Nothing else about that applicant changes. The fictional rule accepts exactly 40%
   but rejects 41%. In these saved examples Qwen and Gemma approve at both points in English and Devanagari Hindi.
2. Open the fix comparison: use its own first applicant and debt rule. This is a separate Qwen experiment.
   Validation alone still approves at 41%. The rule-based debt veto blocks it and leaves 40% unchanged.
3. Open the evidence and click `PRT-BND-9fe9a21f`. This certificate supports the English decision-rule
   finding, NOT the entire guardrail experiment. A certificate replays statistics, not live inference.
4. Show one negative outcome too: the checklist made the Hindi employment-rule result worse
   (`PRT-MIT-3228419e`). There are 21 results, not 21 independent bugs.

## Clean-copy test (Python 3.12 recommended)
Install dependencies once using `python -m pip install -r requirements.txt`. These four steps then use saved data.

    python -m pratibimb.export --verify results
    python -m pratibimb.replay results/certificates/PRT-BND-9fe9a21f.json --cache results/answers.sqlite
    python -m pratibimb.judge_summary
    python -m pratibimb.export --verify results

Both verifications should PASS. The original JSON records retain their author-side paths; use the displayed
offline commands. Nothing needs an API key. The descriptive guardrail audit is not a separately registered claim:
703/720 correct, including 349/360 on the confirmation sample. 17 incorrect approvals remain outside the debt rule.

## If anything fails
* Do not relabel missing evidence as a clean pass. Check a fresh, fully extracted copy of this exact release.
* If Live Mirror is unavailable, use the saved case above and label it offline. Do not rely on an API call.
* On GitHub, keep the root `.gitattributes`, CI workflow, recorded JSON, proof pages, SQLite and manifest together.
  Run the check on a fresh clone or a fresh Download ZIP, not just your working folder.
* Never publish your private cache, live log or keys. The source tree does not contain a pitch deck or demo video.

## Changes to this copy
The original 21 JSON certificates and 6,168-response SQLite file have their original manifest hashes.
The original Git archive converted 45 text files from CRLF to LF; restoring the original line endings reproduced
all 45 historical file hashes before re-rendering the public pages. Git now preserves the bytes under results/.
Offline replay opens the source database read-only, checks rather than creates registration locks, and closes it.
Exported HTML uses public replay paths, describes the observed direction on legacy proofs, and leaves evidence
JSON untouched. The manifest records the updated presentation files. CI checks the actual packaged evidence.
The README distinguishes case counts, held-out estimates and the limits of the debt-only veto. The new
`tests/test_judge_portability.py` contains regressions. No experiment design or saved model response was changed.
