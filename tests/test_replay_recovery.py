"""Network-free recovery gates for a failed replay session."""
from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
import tempfile
import unittest

from generation.limits import effective
from generation.records import digest, save, write_record
from generation.transport import RequestFailure
from research_protocol.replay_recovery import can_resume


def failure(kind="stream_idle", **kw):
    return dict(state="failed", error=RequestFailure(kind, retryable=True, **kw).info)


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        name = "replay16-v19b-80-v1"
        self.run = self.root / "lab/runs" / name
        self.gen = self.run / "result/generation"
        self.uid = "c" * 32
        pair = dict(id=name, key="v19b")
        cfg = dict(concurrency=20, max_attempts=6, timeout_seconds=60, retry_max_seconds=60)
        self.snap = dict(pair=pair, synthetic=False, pair_sha256=digest(pair), config=cfg)
        self.session = dict(session_id=self.uid, status="failed", attempts_started=7,
                            peak_active_requests=20, peak_open_streams=19, active_requests=0,
                            open_streams=0, transport_limits=effective(cfg))
        self.rows = [failure() for _ in range(6)]
        self.parallel = failure("session_interrupted")
        self.reason = "Generation failed for A at summary, attempt 6: stream_idle, HTTP None, provider code None"
        self.rejected = dict(state="rejected", reason="summary_ambiguous_fields", response={})

    def fixture(self):
        save(self.run / "status.json", dict(session=1, stage="generation", status="failed", reason=self.reason))
        save(self.gen / "sessions" / (self.uid + ".json"),
             dict(self.session, error="RuntimeError: " + self.reason))
        write_record(self.gen / "snapshot.json", self.snap)
        for sid, attempts in (("A", self.rows), ("B", [self.parallel])):
            path = self.gen / "documents" / hashlib.sha256(sid.encode()).hexdigest() / "summary"
            token = digest(dict(snapshot_sha256=digest(self.snap), source_id=sid, stage="summary",
                                request_sha256=digest({})))
            write_record(path / "request.json", dict(source_id=sid, stage="summary", payload={},
                                                     stage_sha256=token))
            for i, row in enumerate(attempts, 1):
                write_record(path / f"attempt-{i:06d}.json",
                             dict(row, session_id=self.uid, stage_sha256=token, attempt=i))

    def allowed(self):
        self.fixture()
        return can_resume(self.root, "v19b")

    def test_once_with_cancelled_sibling(self):
        self.assertTrue(self.allowed())
        save(self.gen / "sessions" / ("a" * 32 + ".json"), self.session)
        self.assertFalse(self.allowed())

    def test_mixed_session_not_answer_exhaustion(self):
        self.rows[1:] = [self.rejected] * 5
        self.reason = ("Replay session attempt budget exhausted for A at summary, "
                       "5 answers recorded: summary_ambiguous_fields")
        self.assertTrue(self.allowed())
        self.rows[0] = failure("session_interrupted")
        self.assertFalse(self.allowed())
        self.rows[0] = self.rejected
        self.assertFalse(self.allowed())
        self.reason = "Replay answer budget exhausted for A at summary after 6 answers: summary_ambiguous_fields"
        self.assertFalse(self.allowed())

    def test_blocked_parallel_or_unresolved_request(self):
        for other in (failure("http_response", status=401), failure("SSLCertVerificationError"),
                      failure("http_response", status=429, code="insufficient_quota"),
                      failure("stream_error"), dict(state="started"),
                      dict(state="failed", error=RequestFailure("stream_idle").info)):
            with self.subTest(other=other):
                self.parallel = other
                self.assertFalse(self.allowed())

    def test_retry_after(self):
        now = datetime.now(timezone.utc)
        for delay, age, allowed in ((61, 100, False), (60, 2, False), (60, 70, True)):
            with self.subTest(delay=delay, age=age):
                self.parallel = failure("http_response", status=503, retry_after=delay)
                self.parallel["finished_at"] = (now - timedelta(seconds=age)).isoformat()
                self.assertEqual(self.allowed(), allowed)

    def test_incomplete_or_corrupt_evidence(self):
        self.assertFalse(can_resume(self.root, "v19b"))
        self.fixture()
        save(next(self.gen.rglob("attempt-*.json")), dict(record={}, sha256="wrong"))
        self.assertFalse(can_resume(self.root, "v19b"))
        self.session["attempts_started"] = 8
        self.assertFalse(self.allowed())
        self.session.update(attempts_started=7, active_requests=1)
        self.assertFalse(self.allowed())
        self.session.update(active_requests=0, peak_active_requests=21)
        self.assertFalse(self.allowed())
        self.session["peak_active_requests"] = 20
        self.reason = "Server Retry-After exceeds 60 s. Pausing without an early retry."
        self.assertFalse(self.allowed())
