"""Durable bounded scheduler for summary → screening → article."""
from contextvars import copy_context
import hashlib
import heapq
import itertools
import os
import platform
import ssl
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

from pipeline.profiling import span
from .protocol import MODULE, PAIR_PATH, request, settings, source_inventory, validate_pair
from .records import digest, load, read_record, save, utc, write_record
from .screening import summary_length_screening
from .limits import effective, retry_delay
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
        return frozen
    if out.exists() and any(out.iterdir()):
        raise ValueError("Generation directory contains files without a run snapshot")
    pair = load(PAIR_PATH)
    validate_pair(pair)
    frozen = {**protocol, "pair": pair, "pair_sha256": digest(pair)}
    write_record(path, frozen)
    return frozen


class Stage:
    def __init__(self, directory, sid, name, payload, signature):
        self.name = name
        self.sid = sid
        self.payload = payload
        self.path = directory / name
        self.key = digest({"snapshot_sha256": signature, "source_id": sid, "stage": name,
                           "request_sha256": digest(payload)})
        self.tries = 0
        self.previous = 0
        self.complete = None

    def prepare(self):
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
            if row["state"] == "succeeded":
                self.complete = row["response"]
            elif row["state"] not in ("started", "failed"):
                raise ValueError(f"Unknown attempt state: {path}")
            self.previous = i

    def run(self, session):
        if session.stop.is_set():
            raise RequestFailure("session_interrupted", retryable=True)
        self.tries += 1
        i = self.tries + self.previous
        source = session.sources[self.sid]
        with span("generation.attempt", source_id=self.sid, lang=source["lang"], stage=self.name, attempt=i,
                  synthetic=session.synthetic, retry_in_session=self.tries > 1):
            return self._request(session, i)

    def _request(self, session, i):
        path = self.path / f"attempt-{i:06d}.json"
        attempt = {"stage_sha256": self.key, "attempt": i, "session_id": session.id,
                   "started_at": utc(), "state": "started"}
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
        with span("generation.attempt.write_success"):
            write_record(path, {**attempt, "state": "succeeded", "finished_at": utc(),
                                "duration_seconds": time.monotonic() - start, "response": response})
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
            job.prepare()
        if job.complete is not None:
            with span("generation.reuse_response", source_id=sid, lang=source["lang"], stage=stage, attempt=job.previous):
                self.accept(job, job.complete)
        else:
            self.enqueue(job)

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
            if not info["retryable"] or job.tries >= self.config["max_attempts"]:
                raise RuntimeError(
                    f"Generation failed for {job.sid} at {job.name}, attempt {job.previous + job.tries}: "
                    f"{info['kind']}, HTTP {info['http_status']}, provider code {info['provider_code']}") from None
            delay = retry_delay(self.config, job.tries, info["retry_after_seconds"])
            if delay is None:
                raise RuntimeError("Server Retry-After exceeds 60 s. Pausing without an early retry.") from None
            self.enqueue(job, delay)
        else:
            self.accept(job, response)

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
        self.update("starting")
        executor = ThreadPoolExecutor(max_workers=self.config["concurrency"], thread_name_prefix="generation")
        try:
            for sid, source in self.sources.items():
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
        return list(self.rows.values())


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
