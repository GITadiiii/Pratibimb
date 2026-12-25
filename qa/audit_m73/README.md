# Pratibimb M7.3 | Rehearsal checks for 83a63f8

**Go for the local release checks. Hold the push and export until local evidence and links pass.**
The uploaded source matches the three previously reviewed M7.2 patch files. Do not reapply that patch.
This kit contains two optional local review tools and a transcript from synthetic fixtures. No model calls, Windows changes, Git actions or updates to your benchmark. This is not a new project release or new evidence.

## PowerShell: existing tools first
From the actual benchmark project root, after writers have finished, with the project environment active and evidence backed up. Run one line at a time. Check $LASTEXITCODE immediately after each native command. Stop for any nonzero exit. Check the hash against your intended release, and check whether your current branch and upstream match your intent.

    git status --short --branch
    git rev-parse --short HEAD
    python qa/audit_m71/release_gate.py

The gate prints Replayed confirmed, Classes and Unregistered runs. Only the gate prints PASS; neither export command promises that string. After a clean first gate:

    python -m pratibimb.fingerprint
    python -m pratibimb.demo
    python qa/audit_m71/release_gate.py --check-pages

Only if you intentionally froze 21 confirmed IDs, add --expected 21 to both gate calls. It checks a count, not a particular list, effect or model. Review the exact IDs, models, versions and classes. Do not change evidence to force the count. Unregistered runs are not confirmed. The reported breakdown 7 rule failures, 4 language differences, 7 improvements, 1 regression and 2 controls is a claim to check on the release machine; the source archive cannot verify it. Do not say “21 bugs”.

### STOP handling
- Missing runs/cache.sqlite or evidence/certificates is expected on a ZIP-only checkout. Use the original working copy. Do not delete or synthesize answers to clear the gate.
- Only if the gate identifies exclusively old or missing HTML and JSON offline replay succeeds: back up existing proof pages first. Preview with python -m pratibimb.rerender --certs evidence/certificates. Add --write only after reviewing the preview. The command makes .html.old copies of existing pages. Recheck with the first gate and regenerate both exports. Do not edit JSON or the answer database.
- Missing/invalid JSON, rejected replay, altered examples, version/registration mismatch or count mismatch: stop. Preserve the evidence. Use a last verified offline copy for rehearsal only.
- The dashboard, demo and evidence folders are ignored by Git. A code push is not a portable proof pack and does not demonstrate public access. Look at git status --short --branch and git log --oneline origin/main..HEAD using an up-to-date tracking branch. Never publish .env, runs/, raw live logs, or the entire certificate folder by default. Review prompts and model outputs for privacy. Confirm how a judge can access a safe, reviewed saved-answer subset before claiming independent replay on another computer. Replay of saved answers is distinct from generation of new answers.

## Optional: read-only check of saved pages and proof links
Extract this ZIP OUTSIDE the repo. Run the following from the trusted repository root, after both builders. Substitute the actual absolute path to the script. The script calls your existing offline gate with --check-pages and only then examines the generated page inventory. No code patch, API key or provider needed.

    python "C:\Temp\Pratibimb-review\rehearse.py"

It prints the classes, unregistered run count, matched saved examples, proof link counts and items that require manual export review. Optional: --expected 21 for a deliberately frozen 21-ID snapshot only. Stop writers before running. The gate uses a temporary database snapshot; the helper reads the exported pages, not private API keys. Confirmed certificate links are resolved from both pages and checked for corresponding HTML and JSON. The inventory is deliberately conservative: extra notes, unrelated files, historical certificates, .old copies and folders can all produce HOLD even when replay is fine. That means review the files individually for a clean separate export. Do not delete historical records. READY is for browser rehearsal; it does not prove model quality, verify another computer or sanitize content.

## Judge moment: test exactly one change
Use the saved decision-boundary view. Pick a single applicant and debt rule. Compare 40% and 41% in the same model and language. Open each reply. Hold the other details fixed. Do not combine the live 46% and 40% presets: their applicant details differ. For the live structured tab start with the 40% preset and change only monthly debt from 40000 to 41000, leaving the synthetic income at 100000. The reference rule changes from ELIGIBLE to INELIGIBLE. If a live model gets both right, report that. For the separate testing-a-fix view select Debt, then compare validation and the policy guardrail for one saved applicant. The two views may use different applicant samples. Do not imply they are a single linked person, or that the model learned the rule. Candidate counts are saved discovery examples, not confirmation statistics. Keep the static verified export as the main path.

## Extra parser checks
    python "C:\Temp\Pratibimb-review\extra_cases.py"

Uses regenerated synthetic designs, not recorded provider results. Flags uncertain or contradictory free-form answers that received a binary score. Intentionally returns 1 when a conservative product expectation is missed (7 of 12 examples flagged on this revision). This does NOT invalidate the structured benchmark. Treat free-text scoring as exploratory and withhold a decision on meaning conflicts. Test Markdown openings, corrections and uncertainty across all four language forms. Do not rely on an ever-growing list of uncertainty phrases as proof of semantic understanding.

## Scope
Tests were run offline using Python 3.12 and Node.js on Linux. The UI probes use a mocked DOM and network. No Windows browser, actual SQLite evidence, real certificate inventory, remote Git status or model run is verified. The CLI exercise used an isolated test database with two synthetic fixture certificates, not your real results. Logs below record local consistency only.
