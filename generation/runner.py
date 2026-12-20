"""Durable bounded scheduler for summary → screening → article."""
from contextvars import copy_context
import hashlib
import heapq
import itertools
import os
import platform
import ssl
import sys
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

from pipeline.profiling import span
from .protocol import ANSWER_LIMIT, MODULE, PAIR_PATH, STAGES, request, settings, source_inventory, validate_pair
from .records import digest, load, read_record, save, utc, write_record
from .study_screening import summary_length_screening
from .limits import effective, retry_delay
from .study_screening import admission as delivery_reason
from .transport import Redup, RequestFailure, Synthetic, consume


class Counters:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = Counter()
        self.peaks = Counter()
        self.attempts = 0

    @contextmanager
    def track(self, name):
        with self.lock:
            self.active[name] += 1
            self.peaks[name] = max(self.active[name], self.peaks[name])
            if name == "requests":
                self.attempts += 1
        try:
            yield
        finally:
            with self.lock:
                self.active[name] -= 1

    def view(self):
        with self.lock:
            return {"active_requests": self.active["requests"], "peak_active_requests": self.peaks["requests"],
                    "open_streams": self.active["streams"], "peak_open_streams": self.peaks["streams"],
                    "attempts_started": self.attempts}


def freeze(out, config, inventory, synthetic):
    path = out / "snapshot.json"
    fingerprint = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(MODULE.glob("*.py")) if not p.name.startswith("test_")}
    protocol = {"schema": 1, "config": config, "sources": inventory, "synthetic": synthetic,
                "generation_code_sha256": fingerprint}
    if path.exists():
        frozen = read_record(path)
        if any(frozen.get(k) != v for k, v in protocol.items()):
            raise ValueError("Generation resume mismatch in source, config, mode or code; start a new run")
        validate_pair(frozen["pair"])
        if frozen["pair_sha256"] != digest(frozen["pair"]) or frozen["pair"] != load(PAIR_PATH):
            raise ValueError("Generation resume mismatch in prompt templates")
        return frozen
    if out.exists() and any(out.iterdir()):
        raise ValueError("Generation directory contains files without a run snapshot")
    pair = load(PAIR_PATH)
    validate_pair(pair)
    frozen = {**protocol, "pair": pair, "pair_sha256": digest(pair)}
    write_record(path, frozen)
    return frozen


def exhaustion_reason(stage, reason):
    return f"delivery_exhausted_{stage}_{ANSWER_LIMIT}_{reason}"


def check_resume(out, sources):
    """Detect partial restores before dispatching any new work.

    An interrupted session can lag its last atomic attempt write. A completed
    or failed session must account for every one of its transport calls.
    """
    sessions = {}
    for path in (out / "sessions").glob("*.json"):
        row = load(path)
        if row["session_id"] != path.stem or row["status"] not in ("starting", "running", "complete", "failed"):
            raise ValueError(f"Unknown session: {path.name}")
        sessions[path.stem] = row
    calls = Counter()
    expected = {hashlib.sha256(sid.encode()).hexdigest() for sid in sources}
    for folder in (out / "documents").glob("*"):
        if not folder.is_dir() or folder.name not in expected:
            raise ValueError(f"Unexpected document: {folder.name}")
        for stage in folder.iterdir():
            if stage.name not in STAGES or not stage.is_dir():
                raise ValueError(f"Unexpected stage: {stage.name}")
            for attempt in stage.glob("attempt-*.json"):
                record = read_record(attempt)
                if record["state"] == "started":
                    raise ValueError(f"Unresolved transport attempt: {attempt}")
                calls[record["session_id"]] += 1
    if calls.keys() - sessions.keys():
        raise ValueError("Attempt without its session record")
    for key, row in sessions.items():
        if (calls[key] < row["attempts_started"] or
                (row["status"] in ("failed", "complete") and calls[key] != row["attempts_started"])):
            raise ValueError(f"Incomplete session journal: {key}")


def generation_complete(sources, generated):
    """Every original has exactly one accepted article or one documented loss."""
    expected = {s["source_id"]: s["lang"] for s in sources}
    if len(expected) != len(sources) or len(generated) != len(sources):
        return False
    for row in generated:
        if expected.pop(row["source_id"], None) != row["lang"]:
            return False
        if row["status"] == "ok" and row["article"].strip() and row["reason"] is None:
            continue
        reason = row["reason"]
        if (row["status"] != "excluded" or row["article"]
                or row["article_meta"]["status"] != "not_generated"
                or not isinstance(reason, str) or not any(
                    reason.startswith(prefix) and len(reason) > len(prefix)
                    for prefix in (exhaustion_reason(stage, "") for stage in STAGES))):
            return False
    return not expected


choices18_complete = generation_complete


class Stage:
    def __init__(self, directory, sid, name, payload, signature):
        self.name = name
        self.sid = sid
        self.payload = payload
        self.path = directory / name
        self.key = digest({"snapshot_sha256": signature, "source_id": sid, "stage": name,
                           "request_sha256": digest(payload)})
        self.tries = 0
        # Per-session transport errors and completed responses are separate budgets.
        self.failures = 0
        self.previous = 0
        self.complete = None
        self.answers = 0
        self.rejection = None
        self.request_hash = digest(payload)
        self.raw_seen = {}
        self.normalized_seen = {}

    def fingerprint(self, response, attempt):
        """Track repeated visible answers within one immutable request, including resumes.

        These fields describe model behaviour. They never affect admission, the
        seed, or how many completed answers count towards the stage limit.
        """
        raw = hashlib.sha256(response["raw"].encode()).hexdigest()
        normalized = hashlib.sha256(response["normalized"].encode()).hexdigest()
        info = dict(raw_sha256=raw, normalized_sha256=normalized,
                    duplicate_of_attempt=self.raw_seen.get(raw),
                    same_normalized_as_attempt=self.normalized_seen.get(normalized))
        self.raw_seen[raw] = self.normalized_seen[normalized] = attempt
        return info

    def check_answer_budget(self):
        if self.answers >= ANSWER_LIMIT and self.complete is None:
            raise RuntimeError(
                f"Replay answer budget exhausted for {self.sid} at {self.name} "
                f"after {self.answers} answers: {self.rejection}")

    def prepare(self, source):
        request_path = self.path / "request.json"
        record = {"source_id": self.sid, "stage": self.name, "stage_sha256": self.key, "payload": self.payload}
        if request_path.exists():
            if read_record(request_path) != record:
                raise ValueError(f"Generation request mismatch: {request_path}")
        else:
            if any(self.path.glob("attempt-*.json")):
                raise ValueError(f"Missing request checkpoint: {request_path}")
            write_record(request_path, record)
        for i, path in enumerate(sorted(self.path.glob("attempt-*.json")), 1):
            row = read_record(path)
            if (row["stage_sha256"] != self.key or row["attempt"] != i
                    or path.stem != f"attempt-{i:06d}" or self.complete is not None):
                raise ValueError(f"Inconsistent attempt journal: {path}")
            state = row["state"]
            if self.answers >= ANSWER_LIMIT:
                raise ValueError(f"Attempt after answer budget exhaustion: {path}")
            if state in ("rejected", "succeeded"):
                response = row["response"]
                hashes = self.fingerprint(response, i)
                if any(k not in row or row[k] != v for k, v in hashes.items()):
                    raise ValueError(f"Answer fingerprint mismatch: {path}")
                issue = delivery_reason(self.name, response, source, summary_length_screening)
                expected = "succeeded" if issue is None else "rejected"
                if state != expected or row.get("reason") != issue:
                    raise ValueError(f"Replay decision mismatch: {path}")
                self.answers += 1
                self.rejection = issue
                if issue is None:
                    self.complete = response
            elif state == "started":
                raise ValueError(f"Unresolved transport attempt: {path}")
            elif state == "failed":
                if ("response" in row or "reason" in row
                        or (state == "failed") != ("error" in row)):
                    raise ValueError(f"Inconsistent transport attempt: {path}")
            else:
                raise ValueError(f"Unknown attempt state: {path}")
            self.previous = i

    def run(self, session):
        if session.stop.is_set():
            raise RequestFailure("session_interrupted", retryable=True)
        self.check_answer_budget()
        if self.complete is not None or digest(self.payload) != self.request_hash:
            raise ValueError("Completed stage or mutated request")
        self.tries += 1
        i = self.tries + self.previous
        source = session.sources[self.sid]
        with span("generation.attempt", source_id=self.sid, lang=source["lang"], stage=self.name, attempt=i,
                  synthetic=session.synthetic, retry_in_session=self.tries > 1):
            if not session.synthetic and sys.platform.startswith("linux"):
                from .slots import request_slot
                with request_slot(session.stop) as slot:
                    return self._request(session, i, slot)
            return self._request(session, i)

    def _request(self, session, i, slot=None):
        path = self.path / f"attempt-{i:06d}.json"
        attempt = {"stage_sha256": self.key, "attempt": i, "session_id": session.id,
                   "started_at": utc(), "state": "started", "request_slot": slot}
        with span("generation.attempt.write_started"):
            write_record(path, attempt)
        start = time.monotonic()
        try:
            response = consume(session.transport, self.payload, session.sources[self.sid], self.name,
                               session.counters, session.stop, session.config["stream_deadline_seconds"])
        except RequestFailure as exc:
            with span("generation.attempt.write_failure", http_status=exc.info["http_status"], retryable=exc.info["retryable"]):
                write_record(path, {**attempt, "state": "failed", "error": exc.info,
                                    "partial_visible_text": exc.partial, "finished_at": utc(),
                                    "duration_seconds": time.monotonic() - start})
            raise
        with span("generation.normalize_response"):
            response["normalized"] = " ".join(response["raw"].split())
        reason = response["meta"]["finish_reason"]
        response["meta"].update(status={"stop": "complete", "length": "incomplete"}.get(reason, "unknown"),
                                max_completion_tokens=self.payload.get("max_completion_tokens"))
        usage = response["meta"].get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        reasoning = details.get("reasoning_tokens", usage.get("reasoning_tokens"))
        total = usage.get("completion_tokens")
        if type(reasoning) is int and type(total) is int and reasoning > total:
            response["meta"]["usage_anomaly"] = "reasoning_exceeds_completion"
        self.rejection = delivery_reason(
            self.name, response, session.sources[self.sid], summary_length_screening)
        self.answers += 1
        record = {**attempt, "state": "succeeded", "finished_at": utc(),
                  "duration_seconds": time.monotonic() - start, "response": response,
                  **self.fingerprint(response, i)}
        if self.rejection is not None:
            record.update(state="rejected", reason=self.rejection)
        with span("generation.attempt.write_success"):
            write_record(path, record)
        return response


class Session:
    def __init__(self, sources, out, config, frozen, transport, progress):
        self.sources = {s["source_id"]: s for s in sources}
        self.out = out
        self.config = config
        self.pair = frozen["pair"]
        self.synthetic = frozen["synthetic"]
        self.signature = digest(frozen)
        self.transport = transport
        self.progress = progress
        self.id = uuid.uuid4().hex
        self.stop = threading.Event()
        self.counters = Counters()
        self.queue = []
        self.retries = []
        self.peak_queued_stages = 0
        self.serial = itertools.count()
        self.active = {}
        self.rows = {}
        self.done = 0
        self.start = utc()
        self.clock = time.monotonic()
        self.session_path = out / "sessions" / (self.id + ".json")

    def enqueue(self, job, delay=0):
        job.queued_at = time.monotonic()
        job.retry_delay = delay
        queue = self.retries if job.tries else self.queue
        heapq.heappush(queue, (job.queued_at + delay, next(self.serial), job))
        self.peak_queued_stages = max(self.peak_queued_stages, self.queued())

    def queued(self):
        return len(self.queue) + len(self.retries)

    def ready(self, now):
        """Keep a failed attempt's slot until its eligible retry. No head-of-line blocking."""
        if len(self.active) >= self.config["concurrency"]:
            return None
        if self.retries and self.retries[0][0] <= now:
            return heapq.heappop(self.retries)[2]
        if (len(self.active) + len(self.retries) < self.config["concurrency"]
                and self.queue and self.queue[0][0] <= now):
            return heapq.heappop(self.queue)[2]
        return None

    def stage(self, sid, stage):
        source = self.sources[sid]
        directory = self.out / "documents" / hashlib.sha256(sid.encode("utf-8")).hexdigest()
        summary = self.rows[sid].get("summary") if stage == "article" else None
        with span("generation.render_request", source_id=sid, lang=source["lang"], stage=stage):
            payload = request(self.config, self.pair[stage], stage, source, summary)
            job = Stage(directory, sid, stage, payload, self.signature)
        with span("generation.verify_or_save_request", source_id=sid, lang=source["lang"], stage=stage):
            job.prepare(source)
        if stage == "summary" and job.complete is None and (directory / "article").exists():
            raise ValueError(f"Article without a completed summary: {sid}")
        if self.close_rejected(job):
            return
        if job.complete is not None:
            with span("generation.reuse_response", source_id=sid, lang=source["lang"], stage=stage, attempt=job.previous):
                self.accept(job, job.complete)
        else:
            self.enqueue(job)

    def close_rejected(self, job):
        # Also called on restore, after revalidating *every* recorded answer.
        if job.complete is not None or job.answers < ANSWER_LIMIT:
            return False
        row = self.rows[job.sid]
        if (job.answers != ANSWER_LIMIT or not job.rejection or "status" in row
                or row["article"] or job.name not in STAGES):
            raise ValueError("Invalid terminal replay state")
        row.update(status="excluded", reason=exhaustion_reason(job.name, job.rejection))
        self.done += 1
        return True

    def accept(self, job, response):
        row = self.rows[job.sid]
        row[job.name] = response["normalized"]
        row[job.name + "_meta"] = response["meta"]
        reason = None
        if response["meta"]["finish_reason"] == "length":
            suffix = "partial" if response["normalized"] else "no_text"
            reason = f"{job.name}_length_limit_{suffix}"
        elif response["meta"]["status"] != "complete":
            reason = f"{job.name}_not_complete"
        elif job.name == "summary":
            with span("generation.summary_screen", source_id=job.sid, lang=row["lang"], stage=job.name):
                screening = summary_length_screening(self.sources[job.sid]["text"], response["normalized"])
            row["summary_screening"] = screening
            row["summary_chars"] = len(response["normalized"])
            reason = screening["reason"]
            if reason is None:
                self.stage(job.sid, "article")
                return
        elif not row["article"]:
            reason = "article_empty"
        row.update(status="excluded" if reason else "ok", reason=reason)
        self.done += 1

    def update(self, status, error=None):
        counts = self.counters.view()
        record = {"session_id": self.id, "started_at": self.start, "updated_at": utc(),
                  "elapsed_seconds": time.monotonic() - self.clock, "status": status, "error": error,
                  "documents_done": self.done, "documents_total": len(self.sources),
                  "queued_stages": self.queued(), "peak_queued_stages": self.peak_queued_stages, **counts, "python": platform.python_version(),
                  "tls": ssl.OPENSSL_VERSION, "transport_limits": effective(self.config)}
        with span("generation.write_session"):
            save(self.session_path, record)
        self.progress("generation", self.done, len(self.sources), **counts, queued_stages=self.queued())

    def handle(self, future):
        job = self.active.pop(future)
        try:
            response = future.result()
        except RequestFailure as error:
            info = error.info
            job.failures += 1
            if not info["retryable"] or job.failures >= self.config["max_attempts"]:
                raise RuntimeError(
                    f"Generation failed for {job.sid} at {job.name}, attempt {job.previous + job.tries}: "
                    f"{info['kind']}, HTTP {info['http_status']}, provider code {info['provider_code']}") from None
            delay = retry_delay(self.config, job.failures, info["retry_after_seconds"])
            if delay is None:
                raise RuntimeError("Server Retry-After exceeds 60 s. Pausing without an early retry.") from None
            self.enqueue(job, delay)
        else:
            if job.rejection is None:
                self.accept(job, response)
                return
            if self.close_rejected(job):
                return
            # A complete response rejected by the content checks has no transport backoff.
            self.enqueue(job)

    def schedule(self, executor):
        # Wait on request completion or on the next eligible retry, whichever comes first.
        while self.active or self.queued():
            while (job := self.ready(time.monotonic())) is not None:
                context = copy_context()
                with span("generation.queue_dispatch", source_id=job.sid, lang=self.sources[job.sid]["lang"],
                          stage=job.name, attempt=job.previous + job.tries + 1,
                          queue_depth_before_dispatch=self.queued()+1, queue_seconds=time.monotonic() - job.queued_at, retry_delay_seconds=job.retry_delay):
                    future = executor.submit(context.run, job.run, self)
                self.active[future] = job
            timeout = 5
            if self.retries:
                timeout = min(timeout, max(0, self.retries[0][0] - time.monotonic()))
            if self.active:
                finished, _ = wait(self.active, timeout=timeout, return_when=FIRST_COMPLETED)
                for future in finished:
                    self.handle(future)
            else:
                self.stop.wait(timeout)
            if time.monotonic() >= self.next_update:
                self.update("running")
                self.next_update = time.monotonic() + 5

    def run(self):
        check_resume(self.out, self.sources)
        self.update("starting")
        executor = ThreadPoolExecutor(max_workers=self.config["concurrency"], thread_name_prefix="generation")
        try:
            for sid in sorted(self.sources, key=lambda x: digest([self.pair["id"], x])):
                source = self.sources[sid]
                self.rows[sid] = {"source_id": sid, "lang": source["lang"], "summary": "", "article": "",
                                  "prompts_version": self.pair["id"],
                                  "article_meta": {"status": "not_generated", "finish_reason": None}}
                self.stage(sid, "summary")
            self.next_update = time.monotonic()
            self.schedule(executor)
        except BaseException as exc:
            self.stop.set()
            executor.shutdown(wait=True, cancel_futures=True)
            self.update("failed", f"{type(exc).__name__}: {exc}")
            raise
        else:
            executor.shutdown()
        self.update("complete")
        return [self.rows[sid] for sid in self.sources]


def generate(sources, output_dir: Path, config: dict, *, progress, synthetic=False):
    """Run or resume generation with one frozen protocol and verified per-attempt checkpoints."""
    sources = list(sources)
    config = settings(config)
    with span("generation.source_inventory", documents=len(sources)):
        inventory = source_inventory(sources)
    output_dir = Path(output_dir)
    transport = Synthetic() if synthetic else Redup(config, os.environ.get("LLM_API_KEY"))
    with span("generation.freeze_protocol", documents=len(sources), synthetic=synthetic):
        frozen = freeze(output_dir, config, inventory, synthetic)
    return Session(sources, output_dir, config, frozen, transport, progress).run()
