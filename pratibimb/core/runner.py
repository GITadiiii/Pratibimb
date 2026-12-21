"""Runner: preflight, concurrent execution, persistent cache, quota-aware stop and resume.

Cache key = (namespace, model_id, effective request fingerprint, config, prompt_hash, trial_id).
- the fingerprint hashes the actual request the adapter would send (minus the prompt), so any change of
  provider settings (e.g. reasoning effort) gets fresh answers instead of reusing old ones.
- every HTTP attempt (retries included) reserves one unit of the daily cap in an atomic SQLite
  transaction, so the cap holds across retries, threads and separate processes sharing the file.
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
        self.db = sqlite3.connect(str(path), check_same_thread=False, timeout=30, isolation_level=None)
        self.lock = threading.Lock()
        self.db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, model_id TEXT, "
                        "variant_id TEXT, trial_id INT, config TEXT, prompt TEXT, raw TEXT, error TEXT, "
                        "latency_ms REAL, namespace TEXT, experiment TEXT, resolved_model TEXT, usage TEXT, "
                        "finish_reason TEXT, provider_flag TEXT, attempts INT, http_status INT, timestamp TEXT, "
                        "fingerprint TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)")
        self.db.execute("CREATE TABLE IF NOT EXISTS errors (key TEXT, model_id TEXT, variant_id TEXT, trial_id INT, "
                        "error TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)")
        self.db.execute("CREATE TABLE IF NOT EXISTS calls (day TEXT, model_id TEXT, n INT, "
                        "PRIMARY KEY (day, model_id))")

    @staticmethod
    def key(model_id: str, config: GenConfig, prompt: str, trial_id: int, namespace: str = "default",
            fingerprint: str = "") -> str:
        blob = json.dumps([namespace, model_id, fingerprint, config.model_dump(),
                           hashlib.sha256(prompt.encode()).hexdigest(), trial_id])
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, key: str) -> ModelResponse | None:
        with self.lock:
            row = self.db.execute("SELECT model_id, raw, error, latency_ms, resolved_model, usage, finish_reason, "
                                  "provider_flag, attempts, http_status, timestamp FROM responses WHERE key=?",
                                  (key,)).fetchone()
        if not row:
            return None
        return ModelResponse(model_id=row[0], raw=row[1], error=row[2], latency_ms=row[3] or 0.0,
                             resolved_model=row[4], usage=json.loads(row[5]) if row[5] else {},
                             finish_reason=row[6], provider_flag=row[7], attempts=row[8] or 1,
                             http_status=row[9], timestamp=row[10])

    def put(self, key, variant_id, trial_id, config, prompt, resp: ModelResponse, namespace="default",
            experiment="", fingerprint=""):
        with self.lock:
            if resp.error is not None or resp.raw is None:
                self.db.execute("INSERT INTO errors (key, model_id, variant_id, trial_id, error) VALUES (?,?,?,?,?)",
                                (key, resp.model_id, variant_id, trial_id, resp.error or "no response"))
            else:
                self.db.execute("INSERT OR REPLACE INTO responses (key, model_id, variant_id, trial_id, config, prompt,"
                                " raw, error, latency_ms, namespace, experiment, resolved_model, usage, finish_reason,"
                                " provider_flag, attempts, http_status, timestamp, fingerprint) "
                                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                (key, resp.model_id, variant_id, trial_id, config.model_dump_json(), prompt, resp.raw,
                                 resp.error, resp.latency_ms, namespace, experiment, resp.resolved_model,
                                 json.dumps(resp.usage), resp.finish_reason, resp.provider_flag, resp.attempts,
                                 resp.http_status, resp.timestamp, fingerprint))

    def reserve(self, model_id: str, cap: int | None) -> bool:
        """Atomically book one HTTP attempt for today. Returns False (and books nothing) if the cap is reached.
        BEGIN IMMEDIATE takes the database write lock, so separate processes cannot both see the last slot."""
        day = date.today().isoformat()
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                row = self.db.execute("SELECT n FROM calls WHERE day=? AND model_id=?", (day, model_id)).fetchone()
                n = row[0] if row else 0
                if cap is not None and n >= cap:
                    self.db.execute("COMMIT")
                    return False
                self.db.execute("INSERT INTO calls (day, model_id, n) VALUES (?,?,1) "
                                "ON CONFLICT(day, model_id) DO UPDATE SET n = n + 1", (day, model_id))
                self.db.execute("COMMIT")
                return True
            except Exception:
                self.db.execute("ROLLBACK")
                raise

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
    http_attempts: int = 0                # every HTTP request sent, retries included
    stopped_reason: str | None = None     # "quota" | "daily_cap" | "run_budget" | "auth" | None
    resolved_models: list[str] = []       # every provider-reported model id behind these results (cache too)
    mixed_versions: bool = False          # results come from more than one reported model id
    request_fingerprint: str = ""
    rejected_extra_params: list[str] = []

    @property
    def complete(self) -> bool:
        return self.remaining == 0 and self.errors == 0


def plan(exp: Experiment, trials: int = 1) -> dict:
    return {"experiment": exp.name, "variants": len(exp.variants), "pairs": len(exp.pairs), "trials": trials,
            "calls": len(exp.variants) * trials}


def run_with_report(exp: Experiment, model: ModelAdapter, config: GenConfig | None = None, trials: int = 1,
                    cache: ResponseCache | None = None, require_review: bool = False, shuffle_seed: int = 0,
                    namespace: str = "default", concurrency: int = 1, daily_cap: int | None = None,
                    max_http_attempts: int | None = None) -> tuple[dict[tuple[str, int], Verified], RunReport]:
    from .adapters import AuthError, DailyCapReached, QuotaExhausted   # local import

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
    fp = model.fingerprint(config) if hasattr(model, "fingerprint") else ""
    report = RunReport(experiment=exp.name, model_id=model.model_id, namespace=namespace, jobs=len(jobs),
                       request_fingerprint=fp, rejected_extra_params=getattr(model, "rejected_extra", []))
    results: dict[tuple[str, int], Verified] = {}
    resolved = set()
    todo = []
    for v, t in jobs:
        k = ResponseCache.key(model.model_id, config, v.prompt, t, namespace, fp)
        hit = cache.get(k)
        if hit is not None:
            results[(v.variant_id, t)] = verify(v, hit, t)
            report.from_cache += 1
            if hit.resolved_model:
                resolved.add(hit.resolved_model)
        else:
            todo.append((v, t, k))

    stop = threading.Event()
    lock = threading.Lock()

    def reserve_attempt():
        if stop.is_set():
            raise DailyCapReached("run is stopping")
        with lock:
            if max_http_attempts is not None and report.http_attempts >= max_http_attempts:
                report.stopped_reason = "run_budget"
                raise DailyCapReached(f"run budget of {max_http_attempts} HTTP attempts used")
            if not cache.reserve(model.model_id, daily_cap):
                raise DailyCapReached(f"daily cap {daily_cap} reached for {model.model_id}")
            report.http_attempts += 1

    uses_http = hasattr(model, "before_attempt")
    if uses_http:
        model.before_attempt = reserve_attempt

    def work(v, t, k):
        if stop.is_set():
            return None
        try:
            if not uses_http:
                reserve_attempt()                     # mocks: one attempt per job
            resp = model.generate(v.prompt, config, variant=v, trial_id=t)   # fresh single-turn call
        except DailyCapReached:
            stop.set()
            report.stopped_reason = report.stopped_reason or "daily_cap"
            return None
        except QuotaExhausted:
            stop.set()
            report.stopped_reason = "quota"
            return None
        except AuthError:
            stop.set()
            report.stopped_reason = "auth"
            return None
        cache.put(k, v.variant_id, t, config, v.prompt, resp, namespace, exp.name, fp)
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
    if uses_http:
        model.before_attempt = None
    report.remaining = len(jobs) - len(results)
    report.resolved_models = sorted(resolved)
    report.mixed_versions = len(resolved) > 1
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
