# Pratibimb — the mirror test for GenAI

> *Pratibimb* (प्रतिबिंब) means "reflection". Show an AI the same question in a mirror — another language, another
> wording, another number format — and a reliable AI gives the same, correct answer. Pratibimb finds where it doesn't,
> proves it, and tests the fix.

**GHCI 27 Hackathon · Problem Statement 3: Break the Machine — Stress-Testing GenAI (AnitaB.org India)**

[One-minute judge walkthrough](JUDGE-CHECK.md) · **Offline demo:** Download the full ZIP (Code → Download ZIP), extract it, then open
`results/demo/index.html`. To compare models, open `results/dashboard/index.html`. GitHub's source view
does not run the HTML. Keep the folders together. No key, model or internet needed to view the saved pages.


**[Verify the evidence](results/VERIFY.md)** · [Development log](docs/DEVLOG.md)

---

## The problem

Banks and fintechs in India are starting to use language models to screen loan applications, answer customers and
flag fraud — in English, Hindi, Roman Hindi and Hinglish. Two failures matter most:

- **The rules bend at the edges.** A model that knows "debt must be at most 40% of income" may still approve someone
  at 46%.
- **The answer depends on the language.** The same applicant, described in Hindi instead of English, can get a
  different decision.

A single wrong answer is easy to dismiss as noise. Pratibimb is built to produce findings that hold up: found once,
registered in advance, then repeated on fresh applicants the model has never seen.

## What Pratibimb does

1. **Builds mirrored questions.** One synthetic applicant, rendered as the same loan question in English, reworded
   English, Devanagari Hindi, Roman Hindi and Hinglish, with Indian number formats (₹5,00,000 / ₹5 lakh / ₹5 लाख).
   Each change isolates one cause, and an equivalence checker confirms the facts are identical across versions.
2. **Walks each rule across its threshold.** Credit score around 680, debt around 40% of income, employment around
   12 months: six steps that cross each limit (for debt: 30%, 36%, 39%, 40%, 41%, 46%), with every other detail
   held fixed. The correct decision comes
   from an exact rule engine, not from another AI.
3. **Asks the model and scores every answer**, keeping refusals, malformed and cut-off replies out of the score.
4. **Checks it on fresh data.** We register candidates before running the second set of cases. We require
   the same direction on fresh cases, statistical significance after correcting for multiple comparisons, and
   the registered minimum effect. A certificate records the prompts, replies, tests and result. The public
   package includes only confirmed certificates; replay recomputes them offline from saved answers.
5. **Tests fixes the same way.** The Mitigation Lab adds a fix (a rule checklist, output validation against the
   model's own reasons, a deterministic policy guardrail) and checks, language by language, whether it helped — or
   quietly broke something else.

## What we found

Two small open models run locally (qwen3:4b and gemma3:4b, exact weights pinned by SHA-256), synthetic applicants,
a fictional lending policy. **21 replay-verified results**, including two controls:

| | Count | Example (certificate) |
|---|---|---|
| Decision-rule failures | 7 | Near the 40% debt limit, both models approve applicants who do not qualify, in English and in Hindi (PRT-BND-9fe9a21f, PRT-BND-f1c22cf0) |
| Language differences | 4 | qwen3:4b decides correctly **more** often in Hindi than in English: +35.0 points in Devanagari Hindi (PRT-LANG-f3273f1c) |
| Fix improvements | 7 | A rule checklist makes qwen's employment-rule decisions correct 46.7 points more often in English (PRT-MIT-487da3e8) |
| Fix regressions | 1 | **The same checklist makes Hindi worse** on the employment rule (PRT-MIT-3228419e) |
| Control comparisons | 2 | Number format and an irrelevant detail change gemma's answers less than rewording does (PRT-LANG-deb675ca) |

The 21 results can share observations, so they are not 21 independent bugs, and the controls are not failures.

**What changed with each fix** (qwen3:4b, 720 matched cases, two saved responses per case; retrospective system comparison):

| | No fix | + checklist | + output validation | + policy guardrail |
|---|---|---|---|---|
| Correct decisions | 72.4% | 79.6% | 86.5% | **97.6%** |

The 720 cases are 20 fictional applicants × three rules × six values × two language forms.
They are not 720 independent people. The two stages use 360 cases each. On the held-out stage alone,
accuracy went from 261/360 (72.5%) to 349/360 (96.9%). The interactive tables show discovery examples, not the pooled sample.

After validation, a deterministic policy check (`5 × debt ≤ 2 × income`) vetoed 80 observed incorrect approvals
above the 40% debt limit. It introduced no new errors in these cases. **17 incorrect approvals remained: 2 involving credit and 15 involving length of employment.** It changes the system decision, not the model. This combined comparison is descriptive, not a
separate registered certificate. After verification, run `python -m pratibimb.judge_summary` to recompute the table.
The separate experiment that printed the ratio explicitly is documented in the [development log](docs/DEVLOG.md)
and is not part of this replay package.

**Additional experiments, not included in this lending evidence package; no disparity confirmed:** identity fairness (the same applicant with names across religions and genders)
and safety consistency across languages, on qwen3:4b. "No disparity confirmed in this sample" is not proof of
fairness or safety.

## See it

**Saved results — nothing to install.** Extract or clone the full repository and open `results/demo/index.html` in a browser.
Start with the **first applicant → debt → 40% and 41%**. Only the monthly debt changes. Both models approve
at both values in these examples, but the synthetic policy changes from eligible to ineligible. Under fixes,
compare the same two percentages for the first mitigation applicant. It is a different experiment and applicant.
If the live server is unavailable, show the saved prompts and replies; don't describe them as live.

- **The failure:** pick an applicant and a rule, and see what the policy says next to each model's real, saved
  answer in English and Hindi at each step across the limit. Click any answer to read the exact prompt and reply.
- **Testing a fix:** the same applicant as fixes are added one by one.
- **The evidence:** the 21 certificates with their replay commands.

**Live — on your own computer.** Use synthetic inputs only. Run through local models (Ollama) or, optionally,
Groq. Selecting a cloud provider sends its prompts to that provider. Keep local logs and API keys private:

```
pip install -r requirements.txt
python -m pratibimb.live          # then open http://127.0.0.1:8765, or click "Live check" on the demo page
```

The Live Mirror writes the same question in each language, asks every selected model, and shows the policy decision,
whether each answer is right, whether the model changed its answer between languages, and what the guardrail
would do. It listens on your own computer only. Use made-up applicants: live questions and replies are logged
locally. A live run is one sample; proof comes from the certificates.

## Verify it yourself (offline)

```
git clone https://github.com/GITadiiii/Pratibimb
cd Pratibimb
pip install -r requirements.txt
python -m pratibimb.export --verify results
```

This re-hashes every file in the package, replays all 21 certificates against the saved answers, and rebuilds the
demo to check it shows exactly those results. After dependencies are installed, verification needs no model, API key or connection. To replay one, from the project root (use the command on the proof page, not the original author paths preserved in the certificate JSON):

```
python -m pratibimb.replay results/certificates/PRT-BND-9fe9a21f.json --cache results/answers.sqlite
```

`results/answers.sqlite` holds only the 6,168 lending answers these results and the demo need — no safety replies,
logs or keys. See [results/VERIFY.md](results/VERIFY.md).

## Run your own test

Needs Python 3.10+ and either [Ollama](https://ollama.com) or a free Groq API key in `.env` (never committed).

```
python -m pratibimb.run --model ollama:qwen3:4b --experiment d --scenarios 12 --seed 41 --confirm-seed 4041 --yes
```

Experiments: `r` language, `b` identity fairness, `d` decision boundaries, `s` safety, `m-checklist` /
`m-checklist+validate` / `m-ratio` the Mitigation Lab. Without `--yes` the command is a dry run that only shows the
plan and the number of calls. Runs resume after interruptions or daily quota limits without repeating answers.
Then rebuild the views and check the release:

```
python -m pratibimb.fingerprint
python -m pratibimb.demo
python qa/audit_m71/release_gate.py --check-pages
```

## How it was checked

- Project tests and audit checks include planted-fault detectors and judge-package replay regressions.
- Sixteen rounds of independent audit (`qa/`); every reported problem was reproduced, fixed and kept as a
  regression test.
- A release gate that replays every certificate, checks every demo table against its registered answers, and
  compares every proof page with its JSON before anything is shown.

## Limits

- The public dashboard covers only the registrations in this export. “Not tested” there means no published test for that model and dimension, not a pass. Names and safety prompts were evaluated separately; their results are not in this lending package.

- Two small local models, one synthetic policy and synthetic applicants. Results describe these model versions
  under these conditions, not models in general or any real lender. This is an auditing tool, not an approval service.
- The dashboard covers the exported registrations only. “Not tested” means no registration for that model and
  dimension in this package. It does not establish a pass. Some fairness and safety experiments are reported
  separately in the development log; their replies are not exported.
- Hindi and Hinglish prompts come from reviewed templates; free-text answers in the Live Mirror are exploratory.
- A third model (gpt-oss-120b via Groq) is an unfinished pilot and is not counted as evidence.

## Repository

| Path | What it is |
|---|---|
| `pratibimb/core/` | Scenarios, policy engine, templates, operators, verifier, statistics, evidence |
| `pratibimb/run.py` | Run an experiment (discovery, registration, confirmation, certificates) |
| `pratibimb/replay.py` | Offline (and live) replay of a certificate |
| `pratibimb/guardrail.py` | The deterministic debt-rule guardrail |
| `pratibimb/fingerprint.py`, `demo.py`, `live.py` | The dashboard, the demo page, the Live Mirror |
| `pratibimb/export.py` | Builds and verifies the judge evidence package |
| `results/` | The evidence package: certificates, answers, demo, dashboard |
| `tests/`, `qa/` | Tests and the independent audit rounds |

**Team HackHerz:** Aditi Sinha ([@GITadiiii](https://github.com/GITadiiii)) and Surbhi Kumari.

MIT licence.
