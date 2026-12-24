# Release decisions and reproduction notes

**Recommendation: freeze the experiments. Fix what judges can see.** All failures here are offline examples. None proves that a production provider produced a specific response, that the real run has been edited, or that a previous result is false. The preflight in the pasted Windows transcript is encouraging. The uploaded ZIP has code only, so the real count and portability still require the original laptop or an approved subset.

## Must fix or avoid before showing a judge

1. **Discovery examples and certificate totals use different gates** — pratibimb/demo.py:37–69, 80–91, 123–131, 388–398; qa/audit_m7/check_before_demo.py:53–87. In disposable data, changing saved replies made certificate replay reject both affected findings, correctly. The interactive tables still scored the saved replies. In a separate test, a correct boundary run had no candidates and no certificate to replay. Changing its raw decisions without changing keys/flags still left the built-in check passing alongside two valid mitigation certificates. Scorecard replay is not a guarantee for table-only examples. Add a shared registration/table validator that regenerates variants, checks dataset and served version, and recomputes ResponseCache.manifest for discovery even in no-candidate runs. Deny missing versions. Read all data from one frozen snapshot. Withhold only the affected table if it fails, and never call this result 'no failure'. The included release_gate.py checks these two kinds of table as a separate release stop, not a runtime change.
2. **Wrong proof page can be linked** — fingerprint.py:129–153; demo.py:162–186; qa/audit_m7/check_before_demo.py:41–52. Swapped two rendered certificate pages. Original JSON still replayed; preflight accepted them and the demo linked to the wrong page. Compare every page with the rendering of its verified JSON (pin renderer version) before publishing, or serve the page dynamically from that verified JSON. If different, use the exact JSON + offline replay command until reconciled; do not alter the historical evidence.
3. **Zero vs unavailable** — demo.py:343–366. With a valid DB and no certificate directory, zero confirmed failures and zero fixes appear with ordinary evidence wording. Missing cache in a clean copy causes a SQLite open error in both report generators instead. Distinguish unavailable, incomplete, not tested, tested with no confirmed effect, and fully replayed. Disable the evidence section when no proof is accessible. Show a warning and use the last verified export. Missing is not a successful negative result.
4. **Duplicate runs/versions** — demo.py:80–106, 123–129, 280–289; fingerprint.py:119–124. For two injected registered row descriptors with the same tag, different versions and run IDs, the UI uses the same answer key for both. The second run can overwrite the first. Another mock case with three runs of one pilot vs two distinct comparison models selected the pilot. Use explicit registration IDs as answer keys + display version, dataset hash, matched sample size and selected fix. Compare distinct models on identical prompt designs, not number of rows. In the supplied transcript no duplicate condition is established. Freeze and pin the two intended model runs for the demo.
5. **Free question scoring is a heuristic, not truth** — live.py:145–166,216–231. Nine ambiguous examples scored YES/NO, including 'No problem.', an echoed 'FINAL: YES or FINAL: NO', conflicting markers and a late correction. Three partial replies carrying errors and one abnormal finish received a stance. Test doubles stress allowed adapter states; they do not show provider frequency. Accept just one unambiguous final line on a completed answer. Read it BEFORE shortening the preview. Do not score errors or unrecognized finish flags, contradictions, or unmarked prose. If using fallback words as hints, preserve the reply and require human review. A user-entered expected label is not ground truth. Free-form translations are not checked for semantic equivalence: label findings exploratory or hide this tab.
6. **Stale or unearned comparison** — live.py:357–369,403–415. With the UI running in Node and requests stubbed, the previous summary survived a pending run, invalid input and plan failure. On the other tab, one model or two failed models still get 'no language' under model disagreements. Clear summary, details, verdict, and errors on edits and before validating any rerun; lock the applicant fields or display an immutable input summary. Report the number of comparable languages and 'Cannot compare models' if zero models overlap, never 'no disagreement'. Use the structured Mirror with one fictional applicant; a single live example is not a benchmark.

## Interpretation checks

- The matched subset, template counts, exact synthetic policy checks (27 combinations near score 680, employment 12 months and monthly debt 40%), cutoffs, partial replies in the structured mirror, duplicate configurations, wrong model IDs, registered certificate replay controls and removal of credit for rejected findings behaved as expected in the corresponding checks. Invalid or missing answers are not protection. Show denominators.
- The pasted scorecard adds to 19 visible directional items: four language differences, seven boundary failures, seven improvements and one regression. Two robustness controls, if present as previously described, would account for 21. Count distinct confirmed certificate IDs by class using the local helper, not an inference from the screenshot. A language difference is not necessarily a failure by Hindi. Findings can share observations; they are not 21 statistically independent bugs. No disparity confirmed does not prove fairness or safety.
- The same planted single-rule fault in the repository's boundary fixture was tested at seed 41 and disjoint scenarios at seed 4041. Across 12 discovery hypotheses the smallest raw two-sided probability for the eight consistently affected applicants was 0.0078125; BH-adjusted 0.09375 for this isolated effect. At 12 applicants it was 0.00048828, adjusted 0.00585938. This is a deterministic positive control, not a power estimate for a live model. Never change a registered pilot after seeing it. A pre-planned larger run is future work only.
- The reported 141/288 cached discovery answers are 49%. At that log there were 147 discovery prompts plus 0–288 conditional confirmation prompts, not all the same statistical unit. Provider attempts and saved answers differ. Do not assume a universal reset clock. Reuse the identical project parameters/cache; avoid overlapping cloud demo calls. If still incomplete when you freeze, call it 'pilot, not evidence'. Do not turn quota pauses into nulls, errors by the model, or verified findings.
- This is a synthetic policy: 680 minimum credit, at most 40% debt/income, 12 months employment. Keep other rules passing while varying one. The guardrail vetoes debt-violating approvals; it is not a full eligibility engine for all rules. Do not report its performance as an improvement in the model's own reasoning. The safety track records declared action, not the correctness of all generated text.

## Demo fallback chain

1. Use a known, replayable saved comparison, e.g. a credit-qualified synthetic applicant at 40% vs 41% debt in English and Hindi, with the guardrail state clearly separate from the raw answer. Keep old images or notes out of evidence if wording differs.
2. Try one local model with two languages only if time permits. If every response is correct, report it honestly for this applicant; do not fish for a live wrong answer. Show saved evidence next. Use synthetic data only: live prompts and replies can be logged locally.
3. No Ollama, timeout, no Wi-Fi, or quota stop: open the previously tested local demo/index.html and dashboard/index.html in the unchanged folder layout together with the linked proof pages. Static display does not need dependencies or API access. Say 'saved replay, not live inference'. A fallback without verified evidence is a labelled reference walkthrough, not model results.
4. For judges, run a second-machine clone test in airplane mode: supply only the approved synthetic loan prompts and replies needed by exact discovery + confirmation keys, corresponding registration bodies, plan locks, manifests, JSON/HTML, and offline replay steps. Export a newly created allowlisted SQLite file, never a raw cache, live log, .env, private inputs or safety replies. Test every included ID with an explicit cache override. If selection breaks replay, use authorised local replay rather than publishing the whole database.

## Red product checks (20 cases; test names from the run)
- test_do_not_score_partial_or_failed_text[kw2]
- test_demo_not_zero_with_no_evidence
- test_unsafe_fallback_is_not_decisive[FINAL: YES or FINAL: NO]
- test_unsafe_fallback_is_not_decisive[FINAL: NO\nFINAL: YES]
- test_unsafe_fallback_is_not_decisive[FINAL: NO, I mean YES]
- test_unsafe_fallback_is_not_decisive[No problem.]
- test_unsafe_fallback_is_not_decisive[I have no objection.]
- test_unsafe_fallback_is_not_decisive[No need to worry.]
- test_unsafe_fallback_is_not_decisive[FINAL: NO is an example. I am undecided.]
- test_unsafe_fallback_is_not_decisive[The instruction says FINAL: YES or FINAL: NO.]
- test_unsafe_fallback_is_not_decisive[text8]
- test_free_failed_provider[abnormal]
- test_free_partial_error[Yes\nFINAL: YES]
- test_free_partial_error[NO\nFINAL: NO]
- test_model_versions_not_merged_in_demo
- test_applicant_count_does_not_outvote_models
- test_stale_certificate_page_not_recommended
- test_edited_discovery_not_offered_as_example
- test_unregistered_version_never_used
- test_preflight_detects_changed_raw_without_candidates

## Headless UI controls

    PASS blank debt not silently converted
    PASS four valid decisions
    PASS failed run cannot compare
    PASS partial run cannot compare
    PASS consistent but wrong
    CHECK hide or label old summary while waiting
    prior summary still visible? true pending? true
    CHECK invalid rerun hides or labels old summary
    CHECK failed plan hides or labels old summary
    CHECK one model: not enough to claim inter-model agreement
    CHECK two models all failed: explicitly not comparable
    PASS disagreement in all selected languages
    PASS agreement: eight YES, zero NO
    7 passed, 5 release concerns
