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
    def __init__(self, path: str | Path = ":memory:", *, read_only: bool = False):
        if read_only:
            # Replaying evidence must not create, migrate or update a database.
            self.db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True,
                                      check_same_thread=False, timeout=30, isolation_level=None)
            self.lock = threading.Lock()
            self.db.execute("BEGIN")  # all reads see the same state until closed
            return
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False, timeout=30, isolation_level=None)
        self.lock = threading.Lock()
        # schema creation + migration under one write transaction: safe with several processes starting at once
        self.db.execute("BEGIN IMMEDIATE")
        try:
            self._create()
            self._migrate()
            self.db.execute("COMMIT")
        except Exception:
            self.db.execute("ROLLBACK")
            raise

    def _create(self):
        self.db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, model_id TEXT, "
                        "variant_id TEXT, trial_id INT, config TEXT, prompt TEXT, raw TEXT, error TEXT, "
                        "latency_ms REAL, namespace TEXT, experiment TEXT, resolved_model TEXT, usage TEXT, "
                        "finish_reason TEXT, provider_flag TEXT, attempts INT, http_status INT, timestamp TEXT, "
                        "fingerprint TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)")
        self.db.execute("CREATE TABLE IF NOT EXISTS errors (key TEXT, model_id TEXT, variant_id TEXT, trial_id INT, "
                        "error TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)")
        self.db.execute("CREATE TABLE IF NOT EXISTS calls (day TEXT, model_id TEXT, n INT, "
                        "PRIMARY KEY (day, model_id))")
        self.db.execute("CREATE TABLE IF NOT EXISTS claims (key TEXT PRIMARY KEY, owner TEXT, ts REAL)")
        # evidence anchors live next to the answers they describe, not in a configurable report folder
        self.db.execute("CREATE TABLE IF NOT EXISTS registrations (registration_id TEXT PRIMARY KEY, body TEXT, "
                        "created TEXT DEFAULT CURRENT_TIMESTAMP)")
        self.db.execute("CREATE TABLE IF NOT EXISTS manifests (namespace TEXT PRIMARY KEY, registration_id TEXT, "
                        "manifest TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)")
        self.db.execute("CREATE TABLE IF NOT EXISTS discovery_locks (discovery_key TEXT PRIMARY KEY, "
                        "registration_id TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)")

    # columns added after the first schema; old cache files are upgraded in place, keeping every row
    _ADDED_COLUMNS = {
        "responses": {"namespace": "TEXT", "experiment": "TEXT", "resolved_model": "TEXT", "usage": "TEXT",
                      "finish_reason": "TEXT", "provider_flag": "TEXT", "attempts": "INT", "http_status": "INT",
                      "timestamp": "TEXT", "fingerprint": "TEXT", "provenance": "TEXT"},
        "errors": {"namespace": "TEXT", "stop_reason": "TEXT"},
    }
    SCHEMA_VERSION = 3

    def _migrate(self):
        for table, cols in self._ADDED_COLUMNS.items():
            have = {r[1] for r in self.db.execute(f"PRAGMA table_info({table})")}
            for col, typ in cols.items():
                if col not in have:
                    self.db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
        self.db.execute(f"PRAGMA user_version = {self.SCHEMA_VERSION}")

    # ---- registrations and the one-plan-per-discovery lock (transactional) ----
    def store_registration(self, rid: str, body: str) -> str:
        """Write-once. Returns the stored body (the first one wins)."""
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO registrations (registration_id, body) VALUES (?,?)", (rid, body))
            return self.db.execute("SELECT body FROM registrations WHERE registration_id=?", (rid,)).fetchone()[0]

    def load_registration(self, rid: str) -> str | None:
        with self.lock:
            row = self.db.execute("SELECT body FROM registrations WHERE registration_id=?", (rid,)).fetchone()
        return row[0] if row else None

    def discovery_owner(self, discovery_key: str) -> str | None:
        """A verifier checks an existing lock. It must never create a missing one."""
        with self.lock:
            row = self.db.execute("SELECT registration_id FROM discovery_locks WHERE discovery_key=?",
                                  (discovery_key,)).fetchone()
        return row[0] if row else None

    def lock_discovery(self, discovery_key: str, rid: str) -> str:
        """Returns the registration id that holds the lock for this discovery (rid if it is ours)."""
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO discovery_locks (discovery_key, registration_id) VALUES (?,?)",
                            (discovery_key, rid))
            return self.db.execute("SELECT registration_id FROM discovery_locks WHERE discovery_key=?",
                                   (discovery_key,)).fetchone()[0]

    def commit_manifest(self, namespace: str, rid: str, manifest: str) -> str:
        """Write-once commitment to a run's complete answers; returns the committed value (first wins)."""
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO manifests (namespace, registration_id, manifest) VALUES (?,?,?)",
                            (namespace, rid, manifest))
            return self.db.execute("SELECT manifest FROM manifests WHERE namespace=?", (namespace,)).fetchone()[0]

    def committed_manifest(self, namespace: str) -> str | None:
        with self.lock:
            row = self.db.execute("SELECT manifest FROM manifests WHERE namespace=?", (namespace,)).fetchone()
        return row[0] if row else None

    def manifest(self, exp, model_id: str, config: GenConfig, trials: int, namespace: str, fingerprint: str,
                 provenance: str) -> str | None:
        """SHA-256 over EVERY stored answer of a run (variant, trial, full raw reply, served model, finish flags).
        None if any answer is missing. Editing any stored reply changes it."""
        h = hashlib.sha256()
        for v in sorted(exp.variants, key=lambda v: v.variant_id):
            for t in range(trials):
                r = self.get(self.key(model_id, config, v.prompt, t, namespace, fingerprint, provenance))
                if r is None:
                    return None
                h.update(json.dumps([v.variant_id, t, r.raw, r.resolved_model, r.finish_reason, r.provider_flag],
                                    ensure_ascii=False).encode() + b"\x1e")
        return h.hexdigest()

    # ---- job claiming: one canonical answer per key, even with several runners on one file ----
    def claim(self, key: str, owner: str, ttl: float = 900.0) -> bool:
        import time as _t
        now = _t.time()
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                row = self.db.execute("SELECT owner, ts FROM claims WHERE key=?", (key,)).fetchone()
                if row is None or row[0] == owner or now - row[1] > ttl:
                    self.db.execute("INSERT OR REPLACE INTO claims (key, owner, ts) VALUES (?,?,?)", (key, owner, now))
                    self.db.execute("COMMIT")
                    return True
                self.db.execute("COMMIT")
                return False
            except Exception:
                self.db.execute("ROLLBACK")
                raise

    def release(self, key: str, owner: str):
        with self.lock:
            self.db.execute("DELETE FROM claims WHERE key=? AND owner=?", (key, owner))

    def claimed_by_other(self, key: str, owner: str) -> bool:
        with self.lock:
            row = self.db.execute("SELECT owner FROM claims WHERE key=?", (key,)).fetchone()
        return row is not None and row[0] != owner

    @staticmethod
    def key(model_id: str, config: GenConfig, prompt: str, trial_id: int, namespace: str = "default",
            fingerprint: str = "", provenance: str = "") -> str:
        blob = json.dumps([namespace, provenance, model_id, fingerprint, config.model_dump(),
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

    def put_error(self, key, model_id, variant_id, trial_id, error, namespace="default", stop_reason=None):
        with self.lock:
            self.db.execute("INSERT INTO errors (key, model_id, variant_id, trial_id, error, namespace, stop_reason) "
                            "VALUES (?,?,?,?,?,?,?)", (key, model_id, variant_id, trial_id, error, namespace,
                                                      stop_reason))

    def quarantine(self, key, model_id, variant_id, trial_id, namespace, served):
        """Move an answer that a strict run cannot accept (wrong served model) out of the reusable answers and
        into the errors table, so the job can be regenerated once the right model is back."""
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                self.db.execute("INSERT INTO errors (key, model_id, variant_id, trial_id, error, namespace, "
                                "stop_reason) VALUES (?,?,?,?,?,?,?)",
                                (key, model_id, variant_id, trial_id, f"quarantined: served by {served}",
                                 namespace, "model_substituted"))
                self.db.execute("DELETE FROM responses WHERE key=?", (key,))
                self.db.execute("COMMIT")
            except Exception:
                self.db.execute("ROLLBACK")
                raise

    def put(self, key, variant_id, trial_id, config, prompt, resp: ModelResponse, namespace="default",
            experiment="", fingerprint="", provenance=""):
        """First write wins: an existing answer for this key is never replaced."""
        with self.lock:
            if resp.error is not None or resp.raw is None:
                self.db.execute("INSERT INTO errors (key, model_id, variant_id, trial_id, error, namespace) "
                                "VALUES (?,?,?,?,?,?)",
                                (key, resp.model_id, variant_id, trial_id, resp.error or "no response", namespace))
            else:
                self.db.execute("INSERT OR IGNORE INTO responses (key, model_id, variant_id, trial_id, config, prompt,"
                                " raw, error, latency_ms, namespace, experiment, resolved_model, usage, finish_reason,"
                                " provider_flag, attempts, http_status, timestamp, fingerprint, provenance) "
                                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                (key, resp.model_id, variant_id, trial_id, config.model_dump_json(), prompt, resp.raw,
                                 resp.error, resp.latency_ms, namespace, experiment, resp.resolved_model,
                                 json.dumps(resp.usage), resp.finish_reason, resp.provider_flag, resp.attempts,
                                 resp.http_status, resp.timestamp, fingerprint, provenance))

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
    stopped_reason: str | None = None     # quota|daily_cap|run_budget|auth|model_not_found|model_substituted|None
    resolved_models: list[str] = []       # every provider-reported model id behind these results (cache too);
                                          # "<unknown>" is listed when some answers carried no model id
    mixed_versions: bool = False          # more than one model id, or known and unknown ids mixed
    version_counts: dict = {}             # model id (or "<unknown>") -> number of answers
    requested_model: str = ""             # the model id we asked for
    substituted_models: list[str] = []    # served ids that are NOT the requested model (silent redirects)
    provenance: str = ""
    request_fingerprint: str = ""
    rejected_extra_params: list[str] = []

    @property
    def complete(self) -> bool:
        return self.remaining == 0 and self.errors == 0 and self.stopped_reason != "model_substituted"


def is_substitution(requested: str, served: str | None) -> bool:
    """True when the provider says it served a different model than the one requested.
    A dated/versioned form of the same id (gemini-x-flash -> gemini-x-flash-001) is not a substitution."""
    if not requested or not served:
        return False
    req_l, srv_l = requested.lower(), served.lower()
    for pfx in ("models/",):                            # Gemini's resource prefix is not an organisation
        req_l, srv_l = req_l.removeprefix(pfx), srv_l.removeprefix(pfx)
    if "/" in req_l and "/" in srv_l:                   # both name an organisation: it must match too
        if req_l.split("/")[0] != srv_l.split("/")[0]:
            return True
    req, srv = req_l.split("/")[-1], srv_l.split("/")[-1]
    return not (srv == req or srv.startswith(req + "-0") or srv.startswith(req + "@"))


def plan(exp: Experiment, trials: int = 1) -> dict:
    return {"experiment": exp.name, "variants": len(exp.variants), "pairs": len(exp.pairs), "trials": trials,
            "calls": len(exp.variants) * trials}


def run_with_report(exp: Experiment, model: ModelAdapter, config: GenConfig | None = None, trials: int = 1,
                    cache: ResponseCache | None = None, require_review: bool = False, shuffle_seed: int = 0,
                    namespace: str = "default", concurrency: int = 1, daily_cap: int | None = None,
                    max_http_attempts: int | None = None, provenance: str = "",
                    claim_wait: float = 900.0, stop_on_substitution: bool = False,
                    progress=None) -> tuple[dict[tuple[str, int], Verified], RunReport]:
    from .adapters import AuthError, DailyCapReached, ModelNotFound, QuotaExhausted   # local import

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
    import time as _time
    import uuid as _uuid

    fp = model.fingerprint(config) if hasattr(model, "fingerprint") else ""
    owner = _uuid.uuid4().hex
    requested = getattr(model, "model", "")
    report = RunReport(experiment=exp.name, model_id=model.model_id, namespace=namespace, jobs=len(jobs),
                       requested_model=requested,
                       request_fingerprint=fp, rejected_extra_params=getattr(model, "rejected_extra", []),
                       provenance=provenance)
    results: dict[tuple[str, int], Verified] = {}
    versions: dict[str, int] = {}
    lock = threading.Lock()

    def note_version(resp: ModelResponse):
        with lock:
            vkey = resp.resolved_model or "<unknown>"
            versions[vkey] = versions.get(vkey, 0) + 1

    todo = []
    for v, t in jobs:
        k = ResponseCache.key(model.model_id, config, v.prompt, t, namespace, fp, provenance)
        hit = cache.get(k)
        if hit is not None and stop_on_substitution and is_substitution(requested, hit.resolved_model):
            # never accepted; moved aside and asked again (if the wrong model still answers, the run stops then)
            cache.quarantine(k, model.model_id, v.variant_id, t, namespace, hit.resolved_model)
            hit = None
        if hit is not None:
            results[(v.variant_id, t)] = verify(v, hit, t)
            report.from_cache += 1
            note_version(hit)
        else:
            todo.append((v, t, k))

    stop = threading.Event()

    def guard():
        """Per-run, per-attempt check: run still going, run budget and daily cap not exhausted."""
        with lock:
            if stop.is_set():
                raise DailyCapReached("run is stopping")
            if max_http_attempts is not None and report.http_attempts >= max_http_attempts:
                report.stopped_reason = report.stopped_reason or "run_budget"
                raise DailyCapReached(f"run budget of {max_http_attempts} HTTP attempts used")
            if not cache.reserve(model.model_id, daily_cap):
                raise DailyCapReached(f"daily cap {daily_cap} reached for {model.model_id}")
            report.http_attempts += 1

    uses_guard = getattr(model, "supports_attempt_guard", False)

    def rejected(resp) -> bool:
        """Central provenance gate for EVERY answer path."""
        if stop_on_substitution and is_substitution(requested, resp.resolved_model):
            stop.set()
            with lock:
                report.stopped_reason = report.stopped_reason or "model_substituted"
            note_version(resp)
            return True
        return False

    def work(v, t, k):
        if stop.is_set():
            return None
        # claim the job; if another runner holds it, wait for its answer instead of calling again
        deadline = _time.monotonic() + claim_wait
        while not cache.claim(k, owner):
            hit = cache.get(k)
            if hit is not None:
                if rejected(hit):
                    return None
                with lock:
                    report.from_cache += 1
                return v, t, hit, False
            if stop.is_set() or _time.monotonic() > deadline:
                return None
            _time.sleep(0.05)
        try:
            hit = cache.get(k)                 # answered while we were claiming
            if hit is not None:
                if rejected(hit):
                    return None
                with lock:
                    report.from_cache += 1
                return v, t, hit, False
            try:
                if uses_guard:
                    resp = model.generate(v.prompt, config, variant=v, trial_id=t, attempt_guard=guard)
                else:
                    guard()                    # mocks: one attempt per job
                    resp = model.generate(v.prompt, config, variant=v, trial_id=t)
            except (DailyCapReached, QuotaExhausted, AuthError, ModelNotFound) as e:
                reason = {DailyCapReached: report.stopped_reason or "daily_cap", QuotaExhausted: "quota",
                          AuthError: "auth", ModelNotFound: "model_not_found"}[type(e)]
                stop.set()
                with lock:
                    report.stopped_reason = report.stopped_reason or reason
                if not isinstance(e, DailyCapReached):
                    cache.put_error(k, model.model_id, v.variant_id, t, str(e)[:4000], namespace, reason)
                return None
            if stop_on_substitution and is_substitution(requested, resp.resolved_model):
                # quarantined as an error, never stored as a reusable answer: a resume asks again
                cache.put_error(k, model.model_id, v.variant_id, t,
                                f"quarantined: served by {resp.resolved_model}", namespace, "model_substituted")
                stop.set()
                with lock:
                    report.stopped_reason = report.stopped_reason or "model_substituted"
                    report.new_calls += 1
                note_version(resp)
                return None
            cache.put(k, v.variant_id, t, config, v.prompt, resp, namespace, exp.name, fp, provenance)
            if resp.error is None and resp.raw is not None:
                canonical = cache.get(k) or resp       # first write wins: report the stored answer
                if canonical is not resp and rejected(canonical):
                    return None
                return v, t, canonical, True
            return v, t, resp, True
        finally:
            cache.release(k, owner)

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
        v, t, resp, fresh = out
        if fresh:
            report.new_calls += 1
            if resp.error:
                report.errors += 1
        if resp.error is None:
            note_version(resp)
        results[(v.variant_id, t)] = verify(v, resp, t)
        if progress is not None:
            progress(len(results), len(jobs), v, results[(v.variant_id, t)], resp)
    report.substituted_models = sorted(m for m in versions if m != "<unknown>" and is_substitution(requested, m))
    report.remaining = len(jobs) - len(results)
    report.version_counts = dict(sorted(versions.items()))
    report.resolved_models = sorted(versions)
    report.mixed_versions = len(versions) > 1
    return results, report


def run_experiment(exp: Experiment, model: ModelAdapter, config: GenConfig | None = None, trials: int = 1,
                   cache: ResponseCache | None = None, require_review: bool = False,
                   shuffle_seed: int = 0, namespace: str = "default", concurrency: int = 1,
                   provenance: str = "") -> dict[tuple[str, int], Verified]:
    """Backward-compatible: results only. Raises if the run did not finish (e.g. quota)."""
    results, report = run_with_report(exp, model, config, trials, cache, require_review, shuffle_seed,
                                      namespace, concurrency, provenance=provenance)
    if report.stopped_reason:
        raise RuntimeError(f"run stopped early ({report.stopped_reason}); {report.remaining} jobs remaining. "
                           f"Rerun with the same cache and namespace to resume.")
    return results
