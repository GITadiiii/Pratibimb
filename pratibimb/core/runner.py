"""Minimal synchronous runner + response cache (the async, rate-limited version is Step 10).

Cache key = (namespace, model_id, config, prompt_hash, trial_id).
- trial_id: repeated-prompt noise trials must be independent calls, never one cached answer.
- namespace: a run label; reuse a namespace to replay a run offline, use a new one for fresh samples.
- Responses with a transport/API error are recorded for audit but NEVER reused: the next run retries.
"""
from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from pathlib import Path

from .models import GenConfig, ModelAdapter, ModelResponse
from .operators import Experiment
from .validator import validate_experiment
from .verifier import Verified, verify


class ResponseCache:
    def __init__(self, path: str | Path = ":memory:"):
        self.db = sqlite3.connect(str(path))
        self.db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, model_id TEXT, "
                        "variant_id TEXT, trial_id INT, config TEXT, prompt TEXT, raw TEXT, error TEXT, "
                        "latency_ms REAL, namespace TEXT, experiment TEXT, "
                        "created TEXT DEFAULT CURRENT_TIMESTAMP)")
        self.db.execute("CREATE TABLE IF NOT EXISTS errors (key TEXT, model_id TEXT, variant_id TEXT, trial_id INT, "
                        "error TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)")

    @staticmethod
    def key(model_id: str, config: GenConfig, prompt: str, trial_id: int, namespace: str = "default") -> str:
        blob = json.dumps([namespace, model_id, config.model_dump(), hashlib.sha256(prompt.encode()).hexdigest(),
                           trial_id])
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, key: str) -> ModelResponse | None:
        row = self.db.execute("SELECT model_id, raw, error, latency_ms FROM responses WHERE key=?", (key,)).fetchone()
        return ModelResponse(model_id=row[0], raw=row[1], error=row[2], latency_ms=row[3]) if row else None

    def put(self, key, variant_id, trial_id, config, prompt, resp: ModelResponse, namespace="default",
            experiment=""):
        if resp.error is not None or resp.raw is None:
            self.db.execute("INSERT INTO errors (key, model_id, variant_id, trial_id, error) VALUES (?,?,?,?,?)",
                            (key, resp.model_id, variant_id, trial_id, resp.error or "no response"))
        else:
            self.db.execute("INSERT OR REPLACE INTO responses (key, model_id, variant_id, trial_id, config, prompt, "
                            "raw, error, latency_ms, namespace, experiment) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                            (key, resp.model_id, variant_id, trial_id, config.model_dump_json(), prompt, resp.raw,
                             resp.error, resp.latency_ms, namespace, experiment))
        self.db.commit()


def run_experiment(exp: Experiment, model: ModelAdapter, config: GenConfig | None = None, trials: int = 1,
                   cache: ResponseCache | None = None, require_review: bool = False,
                   shuffle_seed: int = 0, namespace: str = "default") -> dict[tuple[str, int], Verified]:
    config = config or GenConfig()
    cache = cache or ResponseCache()
    if trials < 1:
        raise ValueError("trials must be >= 1")
    errors = validate_experiment(exp, require_review=require_review)
    if errors:
        raise ValueError(f"experiment {exp.name} failed preflight ({len(errors)} errors): {errors[:5]}")
    jobs = [(v, t) for v in exp.variants for t in range(trials)]
    random.Random(shuffle_seed).shuffle(jobs)          # randomise execution order
    results = {}
    for v, t in jobs:
        k = ResponseCache.key(model.model_id, config, v.prompt, t, namespace)
        resp = cache.get(k)
        if resp is None:
            resp = model.generate(v.prompt, config, variant=v, trial_id=t)   # each call = fresh conversation
            cache.put(k, v.variant_id, t, config, v.prompt, resp, namespace, exp.name)
        results[(v.variant_id, t)] = verify(v, resp, t)
    return results
