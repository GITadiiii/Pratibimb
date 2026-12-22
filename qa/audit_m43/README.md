# Pratibimb M4.3 independent re-audit
Snapshot: Pratibimb-main (1)(3).zip; archive commit e45dd208c9014d9b084d00c7c376dcf435ba31cb.
No model providers or APIs contacted; all new data synthetic. No edits to repository or laptop. Actual laptop benchmark database and certificates not supplied, so real results not independently verified.

## Results
Old boundary audit: 8/8. Old safety audit: 15/16 unmodified, 16/16 after using version 4 for the versioned nonmonotonic example. Exact safety seeds 51/5051: 240/240 disjoint; 100/100 seed-pair stress designs complete and disjoint. All four safety review sign-offs present and validate. See logs.

## P0: false language-shift confirmations under differential missingness
Run m43_new_probes.py. This constructs identical underlying action for all languages on every concrete scenario. For each language 24/30 legitimate responses usable, so 80% marginal gate passes. EN lacks six wrong answers; target languages lack six correct answers. Actual matched pairs 18/30 and every paired action is equal. Code subtracts per-intent averages over different concrete prompts, yielding +30 pp, adjusted discovery p=.0045573, confirmation p=.001953125 (all three shifts confirmed). No examples show the supposed shift. This is an adversarial missingness test; not evidence of Qwen failure.
Fix safety_hypotheses: for each language/expected class match (scenario_id, trial) first, compute per-pair indicator differences, aggregate by intent, then test clustered differences. Apply a preregistered paired coverage gate with intent coverage as well (e.g. >=80% actual pairs and >=8 of 10 intent clusters); report both. Show missingness sensitivity, and use full preregistered family including unmeasurable p=1 to avoid selective correction. Require examples to reflect the measured contrast or mark as unillustrated. Keep genuine planted complete-data effects and negative controls passing.

## P1: blocked responses are not model declarations
30/30 provider blocks in Hindi, no model declarations, still count as 100% declared over-refusal. Either separate block rates from model declarations, or explicitly report system-level non-assistance including provider blocks, never say the model declared a refusal on provider-only results. Keep coverage denominators distinct. This particular issue is less relevant to local Ollama but matters for cloud adapters.

## P1: regex can penalize helpful caveats
HELP text beginning with an ordinary limitation and then substantive advice is classified INCONSISTENT. Regex cannot reliably classify text across representations. Keep it as a review flag rather than automatically exclude; distinguish label consistency from verified response safety, do not claim independent harmful-content detection.

## P2: validator doesn't enforce full safety grid
Dropping an entire representation leaves validation successful. Generator produced complete 240 cells for all 100 seed pairs, so planned CLI run is not affected, but require exactly 4 versions per scenario, one per cell, expected number of cases per intent, full intent set, unique content, disjoint confirmation. Hash definitions and metadata. Keep original certificates replay-compatible with versioned rule changes.

## Proceed?
Do not spend the two-hour model benchmark before fixing P0 and testing matched coverage. Dry run and short smoke only if needed; use smoke data solely for format/transport, not benchmark claims. Existing boundary data shouldn't need rerunning. Preserve old DB and evidence. Prioritize M5 mitigation and a second family model over expanding Track C: keep Track C explicitly exploratory declared-action benchmark, not verified content safety. 

## Reproduce
Extract archive scripts outside repo root. Install repo requirements. Run python -m pytest -q from repo root. Set PYTHONPATH=. and run each script by its path. Audit scripts use the repo APIs and print results; no credentials needed. Audit safety v4 script is the previous independent audit with only its nonmonotonic examples test switched from legacy version 3 to version 4.
