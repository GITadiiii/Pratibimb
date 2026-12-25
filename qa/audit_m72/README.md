# Pratibimb | M7.2 release review

**Decision:** run the read-only evidence check locally. Do not publish until both gates pass and you have rehearsed the actual example. No new model run is needed for this review.

Base: d7ec322cf2092dd017e3d7d73aea77fb917ad753 (ZIP comment). This is an optional patch for this revision, not an updated checkout or an evidence bundle. No remote push, laptop sync, real certificate repair, model API call or evidence deletion was performed. Synthetic tests are not model findings.

## What changed, and why

1. **Live form:** A result could remain visible when a different preset was selected; editing during a model request could clear the plan and then crash rendering. Both loan and free-text actions now invalidate old responses and summaries after edits, reject stale completions and recover the Run button. Already sent provider requests can still finish and count toward quota. This is not server-side cancellation.
2. **Saved demo:** Changing applicants could leave an earlier prompt and reply visible. Details clear when the relevant table changes. Saved decisions become keyboard-operable buttons. Rebuild the static demo after applying.
3. **Incomplete evidence:** One valid certificate plus a missing expected proof could look like a fully verified set. The saved demo now identifies partial evidence, lists missing items and warns against publishing it. It also checks registration identity, saved answer status and row metadata more strictly before showing tables. The existing CLI gate already stopped the tested bad evidence cases. The CLI remains mandatory. Does not recover or rewrite evidence.
4. **Free-question stance:** Withhold some explicit uncertainty phrases and replies that open and close with opposing answers. This is a conservative, limited language heuristic, not a general semantic critic. It can both over- and under-flag. The original final-marker rule explains the conflicting-answer case; these are stricter product expectations. Use the structured mirror for policy correctness. Free-question agreement is not truth.
5. **Fixture only:** The stricter example check caught the synthetic Groq test adapter returning its reference model ID. The test double now stamps its own model ID. No assertion, real answer, provider code, threshold, original release gate or registered hypothesis was changed. The stricter guard may hide old examples on purpose; do not hand-edit those records.

## Apply & test without touching your benchmark

Unzip the kit into a separate folder. Start with a clean spare checkout at the commit above, not your active benchmark folder. Use a trusted Python environment with the project requirements and Node.js. Example from the clean checkout root in PowerShell; substitute your kit path. Run commands one at a time; stop after any non-zero exit. If the base differs or the patch does not apply, stop and review the differences, do not force it.

    $kit = "C:\Temp\Pratibimb-review"
    git status --short
    git rev-parse HEAD
    git switch -c review/m72-demo
    git apply --stat "$kit\M72-demo.patch"
    git apply --check "$kit\M72-demo.patch"
    git apply "$kit\M72-demo.patch"
    git diff --stat
    python -m pytest -q tests qa/audit_m71
    node qa/audit_m71/judge_ui_cases.js
    python "$kit\probe.py"
    python "$kit\probe_stance.py"
    node "$kit\probe_ui.js"

Exit code 0 and no REVIEW flags are expected after patching. Before patching, the three extra probes are designed to flag cases on this release. The fresh checkout has no private answers; a STOP about missing evidence there is expected. Do not copy credentials or run the actual benchmark in that spare checkout. If satisfied, review the diff, commit just the two production files and one test fixture on the review branch, then bring the reviewed source into your benchmark working copy while no jobs are writing. Never use git clean/reset on the evidence directory. For a reverse check on exactly the newly patched, otherwise clean files: git apply --reverse --check "$kit\M72-demo.patch". Do not overwrite local edits.

## Release checklist on the machine holding the original synthetic run

Stop writers normally. Keep a backup of the original benchmark database, registrations and certificate tree. Keep a separate last verified static demo copy. Use your project Python environment and correct working directory (the root with runs and evidence). Run each step only if the previous one succeeded; check $LASTEXITCODE after each native command. These actions do not require Ollama, Groq or new answers.

    git status --short --branch
    git rev-parse --short HEAD
    python qa/audit_m71/release_gate.py

On STOP with missing private cache/certs: find the benchmark working directory or restore your complete backup. A clean Git checkout is not that directory. Do not create empty evidence, force the count, delete runs or edit JSON. If the ONLY problems are stale or missing proof HTML and JSON replay is clean, first review the report and back up existing pages (including any .html.old). Only then:

    python -m pratibimb.rerender --certs evidence/certificates
    python -m pratibimb.rerender --certs evidence/certificates --write
    python qa/audit_m71/release_gate.py

For any other STOP, investigate the listed issues before generating pages. Do not treat an incomplete run as a model pass. On PASS:

    python -m pratibimb.fingerprint
    python -m pratibimb.demo
    python qa/audit_m71/release_gate.py --check-pages

Verify the output says PASS, inspect Classes, and check the intended model IDs and registrations. Optional --expected 21 is only for a deliberately frozen release total; it does not check that the IDs are the same, or imply 21 bugs. Review the actual ID list. Offline replay checks saved answers; it is not a new provider run. Try a real certificate offline using its displayed command from the repository root, without --live. Review git status and staged files, and check access on a second machine before publishing. Never publish .env, raw caches, live logs, personal data or unreviewed model outputs.

## Browser rehearsal and demo fallback

- In the structured tab, complete a 46% example. Click the 40% preset: no verdict from the previous applicant should remain. Change an input while a request is pending; only a new run can populate a new summary.
- For a fair one-variable demonstration do NOT compare the 46% and 40% presets as if other details stayed constant. Instead pick one saved applicant on the debt ladder, keep every other field fixed, and compare 40% vs 41%. The synthetic rule includes exactly 40%. Check saved prompts, answers and policy side by side. Do not claim a model made an error unless the selected evidence actually shows one.
- Open the saved reply and then change the applicant. Confirm details disappear in both failure and fixes tables. Use Tab and Enter to open a saved answer. Check Hindi text, links to proof pages, and the page title and totals.
- For free questions, edit the question while a reply is loading. Confirm the previous verdict does not reappear. A contradictory answer should be marked NEEDS REVIEW. The expected answer is user supplied, not a verified policy.
- If patching is impractical: use only a previously checked offline export paired with its own verified source revision. Keep the applicant fixed; avoid rapid edits; reload before switching examples. If a live model answers correctly or times out, describe it honestly. Never claim that the guardrail retrained the model. Do not present any unstaged Groq result as confirmed.
- The count in the team notes is 7 rule failures + 4 language differences + 7 improvements + 1 regression + 2 controls. It is unverified without your private data. Controls are comparison tests, not proof of universal stability.

## Included files

M72-demo.patch changes two product files and one adapter fixture. probe.py runs disposable synthetic evidence cases; probe_ui.js exercises the embedded JavaScript with mocked DOM and fetch, not a full browser; probe_stance.py exercises the response parser. RUNS.txt lists observed case-level results. The ZIP contains no model weights, real applicant records, cache or credentials.
