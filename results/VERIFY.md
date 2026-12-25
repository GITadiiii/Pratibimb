# Pratibimb evidence package

Open `demo/index.html` (the saved failures, fixes and evidence) and `dashboard/index.html` (the per-model
fingerprint) in a browser. No internet, model or API key is needed.

**What it contains:** 21 confirmed results that passed integrity checks and offline replay:
7 decision-rule failures, 4 language differences,
7 fix improvements, 1 fix regression(s) and 2
control comparisons (the model stayed stable; not failures). Results can share observations, so they are not
21 independent bugs. Synthetic applicants and a fictional lending policy only.

`answers.sqlite` holds only what these results and the demo tables need: 6 registered
experiment plans, 6 answer manifests and 6168 saved model answers. Nothing else
from the original run database is included.

## Check it yourself (offline)

From a clone of https://github.com/GITadiiii/Pratibimb with this folder at `results/`:

    pip install -r requirements.txt
    python -m pratibimb.export --verify results

This re-hashes every file, replays every certificate against `answers.sqlite` and rebuilds the demo to confirm it
shows exactly these results. To replay one certificate:

    python -m pratibimb.replay results/certificates/<ID>.json --cache results/answers.sqlite

Replay re-checks the statistics and the registration against the saved answers; it does not ask a model again.
