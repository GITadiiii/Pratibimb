# M3 audit: results after M3.1

| | before (27f9232) | after M3.1 |
|---|---|---|
| Independent M3 audit | 8 / 31 | **30 / 31** |
| Unit tests | 247 | **259** (12 new in `tests/test_m31_regressions.py`) |
| M2 audit / reference loop (30,000 prompts) | 60/61, 0 wrong | 60/61, 0 wrong |

Remaining "fail": *repeat design carried through confirmation* expects 360 calls for a model whose two trials have
opposite effects. Averaged per scenario the effect is 0, so discovery registers no candidates and no confirmation
calls are needed (180). Carry-through with a real effect is proven in `test_trials_carry_through_confirmation`
(360 calls, `trials: 2` in the certificate) and `test_opposite_repeats_average_out` (benchmark mode, not confirmed).

M1 audit shows 3 review "failures" only because the real `reviews.json` (signed by the team) is loaded outside the
test fixture; M2.1 audit's 3 failures are the fixture errors the M3 auditor already identified.

Fixes: smoke = rehearsal with shared budget, no registration/certificates; served-model checks on fresh AND cached
answers, organisation-aware; cross-stage version equality; full plan locked in the registration (hash id), one
confirmation plan per discovery, registration-bound confirmation namespace; BH over all registered candidates;
insufficient evidence never confirms and never crashes; non-zero exit on incomplete/errored/refused confirmation;
same seed refused before calls; trials averaged per scenario in both stages; decision and refusal fairness outcomes;
practical significance from pre-registered wording-noise threshold; contrast-specific examples (interaction = 4
matched answers, paraphrase = original vs reworded); integrity hash + full independent offline verification; live
replay refuses another model version; arithmetic generator scales to 200+ scenarios; dry run shows total budget.
