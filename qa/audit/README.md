# Pratibimb core independent audit

## Reproduce

1. Unzip the unmodified original pratibimb-core.zip.
2. Install its requirements. Use Python 3.12 (audit used 3.12.16, Pydantic 2.13.4, pytest 9.2.0).
3. From the extracted repository root:
   ```bash
   python -m pytest -q
   python demo_mock.py
   python /path/to/audit_pratibimb.py --project . --seeds 100 --output audit_results.json
   python /path/to/audit_round2.py --project . --output round2.json
   ```

The scripts are independent probes, not patches. They need no API keys and do not modify the repository.
A FAIL represents an unmet expected robustness property, not necessarily a distinct bug or test runner crash.
Some expectations (strict JSON schema, separate reason-code correctness, all templates reviewed, exact invariance rather than directional worsening) are recommended product contracts stricter than the original code. The initial probes are diagnostic scripts, not a plug-and-play pytest suite. For future gates, update the specific probe expectations to reflect the chosen documented contract and handle expected exceptions as successful rejections. The second script verifies specific edge cases and logs observed behaviour rather than using a binary score.

## Results

- Original unchanged suite: 25 passed (one external pytest plugin deprecation warning); demo executed successfully.
- Audit: 64 probes, 14 met expectation or diagnostic reporting, 50 unmet expectations. These are overlapping failure manifestations, NOT 50 unique bugs.
- 60,000 nonnegative integer currency render/parse round-trips passed.
- 28,800 generated variants across 100 seeds accepted; this does not establish semantic equivalence.
- 216 eligibility boundary cases agreed with an independent exact-integer reference.
- Deliberate mutation loop: 4000/4000 invalid changes (1000 each score, tenure, income period, policy threshold) escaped validation.
- Null Monte Carlo: 6/100 model interaction intervals excluded 0, not proof of bias; this is consistent with chance and highlights the need for predeclared inference and confirmation. Known injected interaction was positive in all 20 held-out simulation runs, range 14.07–15.00 points.
- Second-round findings include selective refusal, false interaction with incomplete factorial cells, no-op mutation/caching order effects, and bounded hang/crash cases.

## Highest-priority fixes before live testing

1. Validate scenario+spec+rendered prompt and the complete pair graph at experiment preflight; reject unapproved field/representation/operator changes. Bind reviews to template revision hashes, all required reviewer fields and independently reviewed name pool versions.
2. Strictly parse complete finite JSON objects; reject duplicate keys and ambiguous/negative-sign-stripped numeric strings. Separate answer correctness, response validity, and reason-code adherence; define numeric tolerance by task.
3. Report symmetric output disagreement, directional degradation, recovery and both-wrong states separately. Ensure score-only sensitivity and relevant-field direction checks work.
4. Report per-representation and per-cell coverage, unconditional task success and conditional accuracy. Use complete matched factorial cells and sensitivity analysis for missingness; never publish an interaction from mismatched cells. Treat repeated non-responses as non-evaluable; report score variance separately.
5. Enforce scenario/variant ID uniqueness, preflight pair references, validated boundary updates, retryable error policy, run namespace/cache semantics, and non-no-op transformations. Ensure model versions are pinned and trial IDs preserved. Guard against invalid configurations.
6. Fix statistical inference: independent scenario units, balanced name sampling, confidence interval edge cases, multiple comparison control, held-out confirmation and measured repeat baselines.

## File descriptions

- audit_pratibimb.py — independent first-round loop and probes; default 100 seeds.
- audit_results.json / audit_console.log — first round raw records.
- audit_round2.py — targeted second-round diagnostics; includes a bounded subprocess timeout test.
- round2.json / round2.log — second round raw records.

No real LLM was called. No new claims about genuine AI model bias or performance are supported by this audit. Human template and name-list review is still pending; only the offline mock core was inspected.
