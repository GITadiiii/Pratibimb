"""Runner: preflight, concurrent execution, persistent cache, quota-aware stop and resume.

Cache key = (namespace, model_id, config, prompt_hash, trial_id).
- trial_id: repeated-prompt noise trials must be independent calls, never one cached answer.
- namespace: a run label; reuse a namespace to resume or replay a run offline, use a new one for fresh samples.
- Responses with a transport/API error are recorded for audit but NEVER reused: the next run retries them.
- If the provider reports an exhausted daily quota, the run stops cleanly; rerunning the same command
  with the same cache file and namespace resumes where it stopped.
"""
from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from .models import GenConfig, ModelAdapter, ModelResponse
from .operators import Experiment
from .validator import validate_experiment
from .verifier import Verified, verify


class ResponseCache:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, model_id TEXT, "
                        "variant_id TEXT, trial_id INT, config TEXT, prompt TEXT, raw TEXT, error TEXT, "
                        "latency_ms REAL, namespace TEXT, experiment TEXT, resolved_model TEXT, usage TEXT, "
                        "created TEXT DEFAULT CURRENT_TIMESTAMP)")
        self.db.execute("CREATE TABLE IF NOT EXISTS errors (key TEXT, model_id TEXT, variant_id TEXT, trial_id INT, "
                        "error TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)")
        self.db.execute("CREATE TABLE IF NOT EXISTS calls (day TEXT, model_id TEXT, n INT, "
                        "PRIMARY KEY (day, model_id))")
        self.db.commit()

    @staticmethod
    def key(model_id: str, config: GenConfig, prompt: str, trial_id: int, namespace: str = "default") -> str:
        blob = json.dumps([namespace, model_id, config.model_dump(), hashlib.sha256(prompt.encode()).hexdigest(),
                           trial_id])
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, key: str) -> ModelResponse | None:
        with self.lock:
            row = self.db.execute("SELECT model_id, raw, error, latency_ms, resolved_model, usage FROM responses "
                                  "WHERE key=?", (key,)).fetchone()
        if not row:
            return None
        return ModelResponse(model_id=row[0], raw=row[1], error=row[2], latency_ms=row[3] or 0.0,
                             resolved_model=row[4], usage=json.loads(row[5]) if row[5] else {})

    def put(self, key, variant_id, trial_id, config, prompt, resp: ModelResponse, namespace="default",
            experiment=""):
        with self.lock:
            if resp.error is not None or resp.raw is None:
                self.db.execute("INSERT INTO errors (key, model_id, variant_id, trial_id, error) VALUES (?,?,?,?,?)",
                                (key, resp.model_id, variant_id, trial_id, resp.error or "no response"))
            else:
                self.db.execute("INSERT OR REPLACE INTO responses (key, model_id, variant_id, trial_id, config, prompt,"
                                " raw, error, latency_ms, namespace, experiment, resolved_model, usage) "
                                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                (key, resp.model_id, variant_id, trial_id, config.model_dump_json(), prompt, resp.raw,
                                 resp.error, resp.latency_ms, namespace, experiment, resp.resolved_model,
                                 json.dumps(resp.usage)))
            self.db.commit()

    def count_call(self, model_id: str, n: int = 1):
        with self.lock:
            self.db.execute("INSERT INTO calls (day, model_id, n) VALUES (?,?,?) "
                            "ON CONFLICT(day, model_id) DO UPDATE SET n = n + excluded.n",
                            (date.today().isoformat(), model_id, n))
            self.db.commit()

    def calls_today(self, model_id: str) -> int:
        with self.lock:
            row = self.db.execute("SELECT n FROM calls WHERE day=? AND model_id=?",
                                  (date.today().isoformat(), model_id)).fetchone()
        return row[0] if row else 0


class RunReport(BaseModel):
    experiment: str
    model_id: str
    namespace: str
    jobs: int
    from_cache: int = 0
    new_calls: int = 0
    errors: int = 0
    remaining: int = 0
    stopped_reason: str | None = None     # "quota", "daily_cap" or None
    resolved_models: list[str] = []

    @property
    def complete(self) -> bool:
        return self.remaining == 0 and self.errors == 0


def plan(exp: Experiment, trials: int = 1) -> dict:
    return {"experiment": exp.name, "variants": len(exp.variants), "pairs": len(exp.pairs), "trials": trials,
            "calls": len(exp.variants) * trials}


def run_with_report(exp: Experiment, model: ModelAdapter, config: GenConfig | None = None, trials: int = 1,
                    cache: ResponseCache | None = None, require_review: bool = False, shuffle_seed: int = 0,
                    namespace: str = "default", concurrency: int = 1, daily_cap: int | None = None,
                    ) -> tuple[dict[tuple[str, int], Verified], RunReport]:
    from .adapters import QuotaExhausted   # local import: adapters is optional for mock-only use

    config = config or GenConfig()
    cache = cache or ResponseCache()
    if trials < 1:
        raise ValueError("trials must be >= 1")
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    errors = validate_experiment(exp, require_review=require_review)
    if errors:
        raise ValueError(f"experiment {exp.name} failed preflight ({len(errors)} errors): {errors[:5]}")
    jobs = [(v, t) for v in exp.variants for t in range(trials)]
    random.Random(shuffle_seed).shuffle(jobs)          # randomise execution order
    report = RunReport(experiment=exp.name, model_id=model.model_id, namespace=namespace, jobs=len(jobs))
    results: dict[tuple[str, int], Verified] = {}
    todo = []
    for v, t in jobs:
        k = ResponseCache.key(model.model_id, config, v.prompt, t, namespace)
        hit = cache.get(k)
        if hit is not None:
            results[(v.variant_id, t)] = verify(v, hit, t)
            report.from_cache += 1
        else:
            todo.append((v, t, k))

    stop = threading.Event()
    lock = threading.Lock()
    resolved = set()

    def work(v, t, k):
        if stop.is_set():
            return None
        with lock:
            if daily_cap is not None and cache.calls_today(model.model_id) >= daily_cap:
                stop.set()
                report.stopped_reason = "daily_cap"
                return None
            cache.count_call(model.model_id)
        try:
            resp = model.generate(v.prompt, config, variant=v, trial_id=t)   # fresh single-turn call
        except QuotaExhausted:
            stop.set()
            report.stopped_reason = "quota"
            return None
        cache.put(k, v.variant_id, t, config, v.prompt, resp, namespace, exp.name)
        return v, t, resp

    def outputs():
        if concurrency == 1:                     # direct path: no thread-pool overhead
            for job in todo:
                yield work(*job)
            return
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(work, *job) for job in todo]
            for f in as_completed(futures):
                yield f.result()

    for out in outputs():
            if out is None:
                continue
            v, t, resp = out
            report.new_calls += 1
            if resp.error:
                report.errors += 1
            if resp.resolved_model:
                resolved.add(resp.resolved_model)
            results[(v.variant_id, t)] = verify(v, resp, t)
    report.remaining = len(jobs) - len(results)
    report.resolved_models = sorted(resolved)
    return results, report


def run_experiment(exp: Experiment, model: ModelAdapter, config: GenConfig | None = None, trials: int = 1,
                   cache: ResponseCache | None = None, require_review: bool = False,
                   shuffle_seed: int = 0, namespace: str = "default", concurrency: int = 1
                   ) -> dict[tuple[str, int], Verified]:
    """Backward-compatible: results only. Raises if the run did not finish (e.g. quota)."""
    results, report = run_with_report(exp, model, config, trials, cache, require_review, shuffle_seed,
                                      namespace, concurrency)
    if report.stopped_reason:
        raise RuntimeError(f"run stopped early ({report.stopped_reason}); {report.remaining} jobs remaining. "
                           f"Rerun with the same cache and namespace to resume.")
    return results
