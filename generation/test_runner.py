"""Offline acceptance for streaming, bounded concurrency, resume and provenance."""
import io
import json
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from . import runner
from .records import load, read_record
from .screening import summary_length_screening
from .transport import RequestFailure, Synthetic, events


def docs(n):
    return [{"source_id": f"doc-{i}", "lang": "en" if i % 2 else "ru",
             "text": ("Длинный текст с числовыми значениями. " if i % 2 == 0
                      else "A long example with numerical observations. ") * 12 + str(i)}
            for i in range(n)]


class BarrierTransport(Synthetic):
    def __init__(self):
        self.gate = threading.Barrier(20)
        self.lock = threading.Lock()
        self.count = 0

    @contextmanager
    def open(self, payload, source, stage):
        with super().open(payload, source, stage) as chunks:
            def synchronous_stream():
                with self.lock:
                    self.count += 1
                    ordinal = self.count
                if ordinal <= 20:
                    self.gate.wait(timeout=20)
                yield from chunks
            yield synchronous_stream()


class ArticleCrash(Synthetic):
    @contextmanager
    def open(self, payload, source, stage):
        if stage == "article":
            yield iter([json.dumps({"choices": [{"delta": {"content": "Partial"}}]})])
        else:
            with super().open(payload, source, stage) as chunks:
                yield chunks


class TransientFailure(Synthetic):
    def __init__(self):
        self.calls = 0

    @contextmanager
    def open(self, payload, source, stage):
        self.calls += 1
        if self.calls == 1:
            raise RequestFailure("http_response", retryable=True, status=429, retry_after=0)
        with super().open(payload, source, stage) as chunks:
            yield chunks


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name) / "evidence"

    def generate(self, sources, config=None):
        return runner.generate(sources, self.out, config or {}, synthetic=True, progress=lambda *a, **k: None)

    def test_concurrency_and_cached_results(self):
        with patch.object(runner, "Synthetic", BarrierTransport):
            rows = self.generate(docs(24))
        self.assertTrue(all(row["status"] == "ok" for row in rows))
        records = list((self.out / "sessions").glob("*.json"))
        self.assertEqual(len(records), 1)
        session = load(records[0])
        self.assertEqual(session["peak_open_streams"], 20)
        self.assertEqual(session["peak_active_requests"], 20)
        self.assertEqual(session["attempts_started"], 48)
        # Resume works from the run-local pair even if the working template file changes.
        with patch.object(runner, "PAIR_PATH", self.out / "moved.json"):
            self.assertEqual(rows, self.generate(docs(24)))
        self.assertEqual(len(list(self.out.rglob("attempt-*.json"))), 48)
        summary = read_record(next(self.out.glob("documents/*/summary/request.json")))["payload"]
        article = read_record(next(self.out.glob("documents/*/article/request.json")))["payload"]
        self.assertNotIn("max_completion_tokens", summary)
        self.assertEqual(article["max_completion_tokens"], 32768)
        self.assertEqual(summary["chat_template_kwargs"], {"thinking": True})
        self.assertNotIn("temperature", summary)
        self.assertNotIn("top_p", summary)
        self.assertEqual(summary["reasoning_effort"], "max")
        self.assertEqual(summary["seed"], 42)

    def test_failure_resume_and_tamper_detection(self):
        with patch.object(runner, "Synthetic", ArticleCrash):
            with self.assertRaisesRegex(RuntimeError, "stream_ended_before_DONE"):
                self.generate(docs(1), {"max_attempts": 1})
        row = read_record(next(self.out.glob("documents/*/article/attempt-000001.json")))
        self.assertEqual(row["state"], "failed")
        self.assertEqual(row["partial_visible_text"], "Partial")
        self.assertEqual(self.generate(docs(1), {"max_attempts": 1})[0]["status"], "ok")
        self.assertEqual(len(list(self.out.glob("documents/*/summary/attempt-*.json"))), 1)
        self.assertEqual(len(list(self.out.glob("documents/*/article/attempt-*.json"))), 2)
        with self.assertRaisesRegex(ValueError, "resume mismatch"):
            self.generate(docs(2), {"max_attempts": 1})
        good = next(self.out.glob("documents/*/article/attempt-000002.json"))
        data = load(good)
        data["record"]["response"]["raw"] = "broken"
        good.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.generate(docs(1), {"max_attempts": 1})

    def test_retry_journal_and_scope(self):
        with patch.object(runner, "Synthetic", TransientFailure):
            row = self.generate(docs(1), {"retry_initial_seconds": 0.001})[0]
        self.assertEqual(row["status"], "ok")
        bad = read_record(next(self.out.glob("documents/*/summary/attempt-000001.json")))
        self.assertEqual(bad["error"]["http_status"], 429)
        self.assertEqual(len(list(self.out.rglob("attempt-*.json"))), 3)

    def test_length_excludes_entire_pair_and_never_resends_on_resume(self):
        for stage in ("summary", "article"):
            for visible in ("", "Содержание: завершённый блок Профиль: подробный профиль"):
                with self.subTest(stage=stage, partial=bool(visible)):
                    class Limited(Synthetic):
                        @contextmanager
                        def open(self, payload, source, current):
                            if current != stage:
                                with super().open(payload, source, current) as chunks:
                                    yield chunks
                                return
                            yield iter([json.dumps({"choices": [{"delta": {"content": visible},
                                                               "finish_reason": "length"}],
                                                    "usage": {"completion_tokens": 32768}}), "[DONE]"])
                    self.out = Path(self.temp.name) / (stage + str(bool(visible)))
                    reason = stage + ("_length_limit_partial" if visible else "_length_limit_no_text")
                    with patch.object(runner, "Synthetic", Limited):
                        rows = self.generate(docs(1))
                        self.assertEqual(rows, self.generate(docs(1)))
                    row = rows[0]
                    self.assertEqual((row["status"], row["reason"]), ("excluded", reason))
                    self.assertEqual(row[stage + "_meta"]["usage"]["completion_tokens"], 32768)
                    self.assertEqual(len(list(self.out.rglob("attempt-*.json"))), 1 if stage == "summary" else 2)

    def test_sse_framing(self):
        stream = io.BytesIO(b': heartbeat\r\n\r\ndata: {"choices": []}\r\n\r\ndata: [DONE]\n\n')
        self.assertEqual(list(events(stream)), ['{"choices": []}', "[DONE]"])

    def test_screening_and_empty_source(self):
        screening = summary_length_screening("123456", "Content: xyz Profile: as long as desired")
        self.assertIsNone(screening["reason"])
        self.assertIsNotNone(summary_length_screening("12345", "Content: xyz Profile: profile")["reason"])
        self.assertEqual(summary_length_screening("12345", "Intro Content: x Profile: y")["blocks_error"],
                         "unexpected_preamble")
        with self.assertRaisesRegex(ValueError, "Missing text"):
            self.generate([{"source_id": "bad", "lang": "en", "text": "  "}])


if __name__ == "__main__":
    unittest.main()
