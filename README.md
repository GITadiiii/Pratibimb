# Pratibimb — The Mirror Test for GenAI (core engine, Steps 1–8)

India-centric metamorphic + counterfactual stress-testing for LLMs. This repo holds the testing engine
only: no frontend and no real API adapters yet (Steps 9–12).

## Quick start
```bash
pip install -r requirements.txt
python -m pytest -q        # 25 tests: every injected fault is caught, and only that fault
python demo_mock.py        # full Phase-0 design run against six mock models
```

## Layout
| File | Step | What it does |
|---|---|---|
| `core/scenarios.py` | 1 | Canonical scenarios (single source of truth) + borderline-heavy generators |
| `core/policy.py` | 1 | Independent rule engine for the synthetic POLICY_V1 (ground truth) |
| `core/templates.py` | 2 | EN, EN paraphrase, Hindi (Devanagari), Hindi (Roman), Hinglish templates |
| `data/names.py` | 2 | Religion × gender synthetic name pools (DRAFT, needs review) |
| `core/numbers.py` | 4/5 | Indian number rendering (₹5,00,000 / ₹500,000 / ₹5 lakh / ₹5 लाख) and parsing |
| `core/operators.py` | 4 | Rendering, operators, expected relations, Experiment A and B builders |
| `core/validator.py` | 5 | Equivalence validator: money round-trip, monthly period, script, field equality, review gate, optional IndicLID |
| `core/models.py` | 6 | `ModelAdapter` interface; correct mock + 5 faulty mocks |
| `core/verifier.py` | 7 | Deterministic JSON parsing, OK/MALFORMED/REFUSAL/ERROR, ground truth, failure codes F01–F11 |
| `core/runner.py` | (10, minimal) | Validates, shuffles order, caches by (model, config, prompt, **trial_id**) |
| `core/analysis.py` | (11, minimal) | Scenario-level metrics, cluster-bootstrap CIs, identity × language interaction |
| `tests/test_engine.py` | 8 | Detector validation |

## Key design decisions
- **Comparisons isolate one cause each:** LANGUAGE_SWAP = EN→Hindi (Devanagari); SCRIPT_SWAP = Devanagari→Roman Hindi
  (same words); CODE_MIX = Roman Hindi→Hinglish; PARAPHRASE_EN = the wording control.
- **Ground-truth pair violation** = the base was correct and the variant is wrong. This attributes the failure to the transformation.
- **Output contract:** English JSON keys and enums in every language. This may understate native-language output failures (stated limitation).
- **Refusals, malformed output and transport errors** are reported as coverage, never as breaks.

## Before the real-model run (Step 3: manual validation)
1. A fluent Hindi speaker reviews every template in `core/templates.py` and records it in `TEMPLATE_REVIEW`.
   Running with `require_review=True` refuses unreviewed templates.
2. The team reviews the name pools in `data/names.py`. Surnames can also signal caste and region, so check for confounds.
3. Check the Roman Hindi spellings against Aksharantar/Dakshina and the Hinglish wording against COMI-LINGUA.

## Next: Steps 9–12
Gemini and Groq adapters (pinned model IDs; reasoning disabled or stripped; JSON mode), an async rate-limited
resumable runner, BH correction + held-out confirmation, Break Certificates, then the first real run.
