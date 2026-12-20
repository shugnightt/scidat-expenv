"""One HTTPS POST per attempt, streamed SSE, with no implicit SDK retries."""
import hashlib
import http.client
import json
import re
import ssl
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

from pipeline.profiling import span
from .limits import DirectTLS, IdleGuard, LiveEvents


class RequestFailure(RuntimeError):
    def __init__(self, kind, *, retryable=False, status=None, retry_after=None, code=None):
        super().__init__(kind)
        self.info = {"kind": kind, "retryable": retryable, "http_status": status,
                     "retry_after_seconds": retry_after, "provider_code": code}
        self.partial = ""


def retry_after(value):
    if not value:
        return None
    try:
        return max(0, int(value))
    except ValueError:
        try:
            return max(0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return None


def public_error_code(body):
    try:
        error = json.loads(body).get("error", {})
        code = error.get("code")
        if isinstance(code, (int, str)) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", str(code)):
            return str(code)
    except (ValueError, AttributeError):
        pass
    return None


def events(response, *, ticks=False):
    """Decode SSE data records, recognizing EOF without a protocol terminator."""
    data = []
    for line in response:
        line = line.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif line == "" and data:
            yield "\n".join(data)
            data.clear()
        elif ticks and (line.startswith(":") or not line):
            yield None
    if data:
        yield "\n".join(data)


class Redup:
    def __init__(self, config, key):
        if not key:
            raise ValueError("LLM_API_KEY is required for real generation")
        self.config = config
        self.key = key
        self.endpoint = urlsplit(config["base_url"])
        self.tls = ssl.create_default_context()

    @contextmanager
    def open(self, payload, source, stage):
        endpoint = self.endpoint
        guard = IdleGuard(self.config)
        conn = DirectTLS(endpoint.hostname, endpoint.port, self.tls, guard)
        response = None
        try:
            path = endpoint.path.rstrip("/") + "/chat/completions"
            with span("generation.transport.send_request"):
                conn.request("POST", path, body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                             headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json",
                                      "Accept": "text/event-stream"})
            with span("generation.transport.wait_headers"):
                response = conn.getresponse()
            if response.status != 200:
                code = public_error_code(response.read(16384))
                raise RequestFailure("http_response", status=response.status, code=code,
                                     retryable=response.status in (408, 409, 425, 429) or response.status >= 500,
                                     retry_after=retry_after(response.getheader("Retry-After")))
            if response.headers.get_content_type() != "text/event-stream":
                raise RequestFailure("unexpected_response_content_type")
            yield LiveEvents(events(response, ticks=True), guard)
        except (OSError, http.client.HTTPException, RequestFailure) as exc:
            if guard.expired or isinstance(exc, TimeoutError):
                kind = "stream_deadline" if guard.clock() >= guard.end else "stream_idle"
                raise RequestFailure(kind, retryable=True) from None
            raise
        finally:
            guard.close()
            try:
                if response is not None:
                    response.close()
            finally:
                conn.close()


class Synthetic:
    """An in-memory stream using the same parser, queue, journal and screening."""
    @contextmanager
    def open(self, payload, source, stage):
        english = source["lang"] == "en"
        size = len(" ".join(source["text"].split()))
        if size < 2:
            raise ValueError("Synthetic input cannot support a nonempty summary")
        if stage == "summary":
            topic = "Sample observations" if english else "Тестовые наблюдения"
            profile = "Analysis" if english else "Анализ"
            visible = f"<content>{topic[:size // 2].strip()}</content>\n<profile>{profile}</profile>"
        else:
            # Deterministic fixtures exercise the real language, copy and repetition checks.
            tag = int(hashlib.sha256(source["source_id"].encode()).hexdigest()[:8], 16)
            template = ("In sample {} the estimated value was {} for experimental series {}."
                        if english else "В образце {} получена оценка {} для экспериментальной серии {}.")
            sentences = []
            total = 0
            while total < max(800, min(size, 5200)):
                i = len(sentences) + 1
                sentence = template.format(i, (tag + i * i) % 97, tag)
                sentences.append(sentence)
                total += len(sentence) + 1
            visible = " ".join(sentences)
        def chunks():
            yield json.dumps({"model": "synthetic", "id": "offline", "choices": [
                {"index": 0, "delta": {"content": visible}, "finish_reason": "stop"}]})
            yield "[DONE]"
        yield chunks()


def consume(transport, payload, source, stage, counters, stop, deadline_seconds):
    pieces = []
    meta = {"finish_reason": None, "usage": None, "model": None,
            "system_fingerprint": None, "provider_response_id": None}
    start = time.monotonic()
    try:
        with counters.track("requests"), ExitStack() as stack:
            # Includes connection, upload and waiting for the response headers/status.
            with span("generation.transport.open"):
                chunks = stack.enter_context(transport.open(payload, source, stage))
            stack.enter_context(counters.track("streams"))
            stack.enter_context(span("generation.transport.read_stream"))
            for event in chunks:
                if stop.is_set():
                    raise RequestFailure("session_interrupted", retryable=True)
                if time.monotonic() - start > deadline_seconds:
                    raise RequestFailure("stream_deadline", retryable=True)
                if isinstance(chunks, LiveEvents):
                    chunks.guard.remaining()
                if event is None:
                    continue
                if event.strip() == "[DONE]":
                    return {"raw": "".join(pieces), "meta": meta}
                chunk = json.loads(event)
                if "error" in chunk:
                    raise RequestFailure("stream_error", retryable=True, code=public_error_code(event))
                for field, key in (("model", "model"), ("system_fingerprint", "system_fingerprint"),
                                   ("id", "provider_response_id"), ("usage", "usage")):
                    if chunk.get(field) is not None:
                        meta[key] = chunk[field]
                for choice in chunk.get("choices", ()):
                    if choice.get("index", 0) != 0:
                        continue
                    delta = choice.get("delta", {})
                    visible = delta.get("content")
                    # Count active generation, never store the reasoning stream.
                    if isinstance(chunks, LiveEvents) and (visible or delta.get("reasoning_content")
                                                          or delta.get("reasoning") or choice.get("finish_reason")):
                        chunks.guard.progress()
                    if visible is not None:
                        if not isinstance(visible, str):
                            raise RequestFailure("invalid_visible_content")
                        pieces.append(visible)
                    if choice.get("finish_reason") is not None:
                        meta["finish_reason"] = choice["finish_reason"]
            raise RequestFailure("stream_ended_before_DONE", retryable=True)
    except RequestFailure as error:
        error.partial = "".join(pieces)
        raise
    except (http.client.HTTPException, OSError, UnicodeError, ValueError, AttributeError, TypeError) as exc:
        error = RequestFailure(type(exc).__name__, retryable=not isinstance(exc, ssl.SSLCertVerificationError))
        error.partial = "".join(pieces)
        raise error from None
