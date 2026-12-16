"""Read-only admission of one transport recovery. The caller owns the queue lock."""
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re

from generation.limits import effective
from generation.records import digest, load, read_record
from .replay_catalog import version


_NETWORK = {
    "stream_idle", "stream_ended_before_DONE", "gaierror", "TimeoutError",
    "ConnectionResetError", "ConnectionAbortedError", "BrokenPipeError",
    "RemoteDisconnected", "IncompleteRead", "ConnectionRefusedError",
}


def _transient(row):
    err = row["error"]
    if err["retryable"] is not True:
        return False
    status, delay = err["http_status"], err["retry_after_seconds"]
    if err["kind"] == "http_response":
        if (status not in (408, 425, 429, 500, 502, 503, 504)
                or err["provider_code"] not in (None, str(status), "rate_limit_exceeded",
                                                "server_error", "service_unavailable")):
            return False
        if delay is None:
            return True
        elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(row["finished_at"])).total_seconds()
        return type(delay) in (float, int) and 0 <= delay <= min(60, elapsed)
    # A worker cancelled by Session.run is expected, but cannot trigger recovery.
    return (err["kind"] in _NETWORK | {"session_interrupted"} and status is None
            and delay is None and err["provider_code"] is None)


def can_resume(root, key):
    """Only after the original child exited. Never starts or edits a session.

    Check both the reported cause and all parallel attempts. The original runner
    will still verify the frozen implementation, inputs, requests and decisions
    before allowing any POST and will enforce its cumulative six-answer limit.
    """
    try:
        name = version(key)
        run = Path(root) / "lab/runs" / name
        gen = run / "result/generation"
        if (run / "receipt.json").exists() or (run / "result/cohort.json").exists():
            return False
        status = load(run / "status.json")
        only, = (gen / "sessions").glob("*.json")
        session = load(only)
        uid = session["session_id"]
        if (not re.fullmatch("[0-9a-f]{32}", uid) or only.stem != uid
                or status["session"] != 1 or status["stage"] != "generation"
                or status["status"] != "failed" or session["status"] != "failed"
                or session["error"] != "RuntimeError: " + status["reason"]
                or session["active_requests"] != 0 or session["open_streams"] != 0
                or not 0 <= session["peak_open_streams"] <= session["peak_active_requests"] <= 20):
            return False
        snap = read_record(gen / "snapshot.json")
        cfg = snap["config"]
        limits = effective(cfg)
        if (snap["synthetic"] is not False or snap["pair"]["id"] != name
                or snap["pair_sha256"] != digest(snap["pair"]) or cfg["max_attempts"] != 6
                or cfg["concurrency"] != 20 or session["transport_limits"] != limits
                or limits["idle_seconds"] != 60 or limits["retry_seconds"] != 60):
            return False
        signature = digest(snap)
        found, total = False, 0
        paths = sorted((gen / "documents").glob("*/*/attempt-*.json"))
        for path in sorted({p.parent for p in paths}):
            req = read_record(path / "request.json")
            sid, stage = req["source_id"], req["stage"]
            token = digest(dict(snapshot_sha256=signature, source_id=sid, stage=stage,
                                request_sha256=digest(req["payload"])))
            if (stage not in ("summary", "opening", "article") or path.name != stage
                    or path.parent.name != hashlib.sha256(sid.encode()).hexdigest()
                    or req["stage_sha256"] != token):
                return False
            attempts = sorted(path.glob("attempt-*.json"))
            answers, transient = 0, False
            for i, file in enumerate(attempts, 1):
                row = read_record(file)
                total += 1
                if (i > 6 or file.name != f"attempt-{i:06d}.json" or row["attempt"] != i
                        or row["stage_sha256"] != token or row["session_id"] != uid):
                    return False
                state = row["state"]
                if state == "failed":
                    if not _transient(row) or "response" in row:
                        return False
                    transient |= row["error"]["kind"] != "session_interrupted"
                elif state in ("rejected", "succeeded") and "response" in row:
                    answers += 1
                    if "error" in row or (state == "succeeded" and i != len(attempts)):
                        return False
                else:
                    # Including unresolved 'started' attempts with unknown outcome.
                    return False
            if len(attempts) != 6 or state == "succeeded":
                continue
            if answers == 6:
                return False
            if not transient:
                continue
            if state == "rejected":
                reason = (f"Replay session attempt budget exhausted for {sid} at {stage}, "
                          f"{answers} answers recorded: {row['reason']}")
            else:
                err = row["error"]
                if err["kind"] == "session_interrupted":
                    continue
                reason = (f"Generation failed for {sid} at {stage}, attempt 6: "
                          f"{err['kind']}, HTTP {err['http_status']}, provider code {err['provider_code']}")
            found |= status["reason"] == reason
        return found and session["attempts_started"] == total == len(paths)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return False
