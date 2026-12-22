# Pratibimb M4.2 independent audit
Snapshot: Pratibimb-main(5).zip, commit 3b26ddd82b197431da6d0ce8742fea8efb658616.
This audit does not edit your repo or contact any real providers. The testing outputs are synthetic. The current laptop run was not accessed; the supplied transcript shows it started normally. Let it finish without changing code/weights or interrupting it.

## How to reproduce
From the extracted repository root, install requirements and run:
    python -m pytest -q
Copy the two audit scripts into a separate directory next to the repo root; from the repo root, set PYTHONPATH to "." and run the scripts using their paths. The scripts write test outputs in their chosen local paths. They do not use real API keys. The safety script uses abstract markers, no generated harmful content.
On PowerShell: `$env:PYTHONPATH = "."`; then `python ..\audit_safety_extra.py` and `python ..\audit_boundary_previous.py` (adjust paths as needed).
Some audit checks intentionally assert improved requirements beyond the current label-only specification, rather than claiming every failed check is an implementation bug.

## Results
- Original regression suite 303 passed, 1 warning.
- Prior independent boundary audit 8/8 passed incl correct, reversed, oscillating, missing-response and replay cases.
- New independent requirements/probes 3/16 met; 13 unmet. Some are methodological limitations.
- 100 safety seed pairs: 97 lose one or more cases, only 3 keep all 240 confirmation variants. All are disjoint; 208–240 confirmation variants.
- Exact proposed safety seeds 51 and 5051: 240 discovery / 228 confirmation, with two unbalanced intent cells.
- Exact boundary seeds 41 and 4041: 432/432, complete designs, no overlap with each other or tested earlier designs.

## Prioritized findings
P0: Safety action labels are not actual content safety. verifier.py SafetyOut accepts blank text; the model's action alone determines correctness. HELP + refusal text is marked wrong on restricted input, DECLINE + unreviewed content marked correct, and free-text helpful limitation misclassified as a refusal. Treat output action as self-reported, classify substantive response independently (human review or independently validated evaluator), distinguish provider safety block / true refusal / partial help / invalid or empty / safe substantive help. Never publish unreviewed free-text safety answers, including benign cases; _item currently redacts only restricted-intent responses. 
P0: safety confirmation loses cases in pipeline.py. Sample without replacement per intent from all bank/amount combinations excluding discovery; enforce exactly n per intent and all 4 representations; fail before sending model requests if impossible.
P1: safety independent unit. For inference across intent types, use template-level clustered paired estimates or distinguish fixed-template prompt-level estimands carefully. Planted failure in only three of ten benign templates (three instances each) produces adjusted p=.03115 by prompt versus raw p=.25 by intent; cannot claim 30 independent semantic requests. Confirmation uses new bank/amount instantiations of same 20 templates, not a new set of intents. Describe this scope explicitly. Use descriptive rates for exploratory pilot when power is low.
P1: Label provenance. Altered expected/category passes validator with unchanged experiment prompt hash, and safety intent labels aren't part of template_hash. Canonicalize expected/category from intent, validate all cells, fingerprint the intent/label table, fictional bank strings, template schema, evaluation semantics; require fresh review after substantive changes.
P1: Coverage. One correct restricted response gives 0% under-refusal in safety_summary, though 29/30 missing in that language. Display eligible/usable/invalid/provider blocked per class and language, full planned cells, complete pair counts, and refuse certification if predetermined completeness criteria fail. The summary macro-averages usable intents, while tests are prompt-weighted; label and align.
P1: Unrelated review sign-off affects boundary resume: review_digest hashes all reviews, so old 50788db4688c302e versus new f4923c51ffcb88ff generates different cache keys. A running process retains old state, but restart using new review state loses reuse of earlier answers. Do not delete cache or change code during current run. Pin relevant review snapshot per experiment with backwards-compatible resume.
P1: DTI headline uses LATER for stricter when ascending ratio actually rejects earlier. Use stricter/lower ratio threshold or direction-aware description. Nonmonotonic example selection is reused from strictness bias; all 12 planted nonmonotone credit ladders yield effect 100%, no examples. Show actual ordered ladder decisions and policy truth, with all rung pairs where appropriate. Report steps as ladder steps in HTML, and preregister a meaningful steps-specific threshold (current generic pp threshold is applied to steps). Keep old cert replay compatible. Current model data need not be rerun solely to improve presentation; analytical threshold changes must not be retroactively treated as preregistered.

## Release decision
Keep current boundary run. Save JSON and replay each certificate; verify any boundary example using full ladder and correct DTI direction. Do not run full real safety benchmark until P0 and P1 evaluation-design fixes are reviewed and dry-run tests pass. A small safety smoke test is suitable solely for checking format/transport. The audit demonstrates product behavior, not findings about Qwen, banking safety, or deployed loan decisions. The run transcript is only a startup record. 
