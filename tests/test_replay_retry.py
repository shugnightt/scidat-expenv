"""Replay checks exercise a private copy of the real scheduler and its SSE parser."""
from contextlib import contextmanager
import copy
import importlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from generation.records import digest, read_record, write_record
from research_protocol.materialize import ROOT, prospective, serial_writing
from research_protocol.replay_retry import install


SOURCE = {"source_id": "test1", "lang": "ru", "text": "Полный исходный текст. " * 50}
SUMMARY = "Содержание: Первый абзац.\nПрофиль: Заметка."
GOOD = "Готовая работа без служебного обрамления."
BAD = "Вступление.\n## Заголовок\nПродолжение."


class Script:
    def __init__(self, replies):
        self.calls = []
        self.replies = list(replies)

    @contextmanager
    def open(self, payload, source, stage):
        self.calls.append((stage, copy.deepcopy(payload)))
        if not self.replies:
            raise AssertionError("Unexpected generation")
        value = self.replies.pop(0)
        if isinstance(value, Exception):
            raise value
        text, finish = value if isinstance(value, tuple) else (value, "stop")
        yield iter([json.dumps({"choices": [{"delta": {"content": text},
                                             "finish_reason": finish}]}), "[DONE]"])


class ReplayRetryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.checkout = Path(temp.name) / "code"
        self.output = Path(temp.name) / "evidence"
        self.generation = self.checkout / "generation"
        shutil.copytree(ROOT / "generation", self.generation,
                        ignore=shutil.ignore_patterns("__pycache__", "test_*"))
        for path in ("prompts/pair.json", "pipeline/iteration.py", "pipeline/segment_source.py"):
            (self.checkout / path).parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / path, self.checkout / path)

    def load(self):
        install(self.checkout)
        # A fresh package name keeps imports and patches local to this checkout.
        name = "isolated_generation_" + uuid4().hex
        spec = spec_from_file_location(name, self.generation / "__init__.py")
        module = module_from_spec(spec)
        sys.modules[name] = module
        self.addCleanup(self.unload, name)
        spec.loader.exec_module(module)
        self.runner = importlib.import_module(name + ".runner")

    @staticmethod
    def unload(name):
        for key in list(sys.modules):
            if key == name or key.startswith(name + "."):
                del sys.modules[key]

    def generate(self, *replies, **overrides):
        script = self.script = Script(replies)
        config = dict(retry_initial_seconds=0.001, retry_max_seconds=0.004, **overrides)
        with patch.object(self.runner, "Synthetic", return_value=script):
            result = self.runner.generate([SOURCE], self.output, config,
                                          synthetic=True, progress=lambda *args, **kw: None)
        self.assertFalse(script.replies)
        return result[0]

    def attempts(self, stage):
        return sorted(self.output.glob("documents/*/" + stage + "/attempt-*.json"))

    def test_first_acceptable_reply_and_resume(self):
        self.load()
        row = self.generate("invalid", SUMMARY, ("lost text", "length"), BAD, GOOD)
        self.assertEqual(row["article"], GOOD)
        self.assertEqual(row["status"], "ok")
        self.assertEqual(self.generate(), row)
        for stage, issues in (("summary", ["summary_blocks_invalid"]),
                              ("article", ["article_length_limit_partial", "article_markdown_heading"])):
            history = [read_record(p) for p in self.attempts(stage)]
            self.assertEqual([r["state"] for r in history], ["rejected"] * len(issues) + ["succeeded"])
            self.assertEqual([r["reason"] for r in history[:-1]], issues)
            self.assertEqual(history[-1]["response"]["normalized"], row[stage])
        self.assertEqual(read_record(self.attempts("article")[1])["response"]["raw"], BAD)

    def test_transport_failure_and_interruption_keep_one_request(self):
        self.load()
        error = self.runner.RequestFailure("http_response", retryable=True, status=429)
        with self.assertRaisesRegex(RuntimeError, "power loss"):
            self.generate(SUMMARY, BAD, error, RuntimeError("power loss"))
        first = self.script.calls
        self.assertEqual(self.generate(GOOD)["article"], GOOD)
        calls = first + self.script.calls
        self.assertEqual([s for s, _ in calls], ["summary"] + ["article"] * 4)
        self.assertEqual(len({digest(payload) for _, payload in calls[1:]}), 1)
        rows = [read_record(p) for p in self.attempts("article")]
        self.assertEqual([r["state"] for r in rows], ["rejected", "failed", "started", "succeeded"])
        self.assertEqual([r["attempt"] for r in rows], [1, 2, 3, 4])
        self.assertEqual(rows[1]["error"]["http_status"], 429)

    def test_sixth_answer_can_succeed_even_after_restart(self):
        self.load()
        with self.assertRaisesRegex(RuntimeError, "session attempt budget"):
            self.generate(SUMMARY, self.runner.RequestFailure("idle", retryable=True), *([BAD] * 5))
        self.assertEqual(self.generate(GOOD)["article"], GOOD)
        self.assertEqual(len(self.attempts("article")), 7)
        self.assertEqual(len(self.attempts("summary")), 1)

    def test_six_rejections_permanently_stop_even_over_sessions(self):
        self.load()
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "session attempt budget"):
                self.generate(BAD, BAD, max_attempts=2)
        with self.assertRaisesRegex(RuntimeError, "answer budget exhausted.*summary_blocks_invalid"):
            self.generate(BAD, BAD, max_attempts=2)
        with self.assertRaisesRegex(RuntimeError, "answer budget exhausted"):
            self.generate(max_attempts=2)
        self.assertEqual(len(self.attempts("summary")), 6)
        self.assertFalse(self.attempts("article"))

    def test_decisions_are_rechecked_even_with_valid_file_checksums(self):
        self.load()
        self.generate(SUMMARY, BAD, GOOD)
        bad, good = self.attempts("article")
        original = read_record(bad)
        write_record(bad, dict(original, reason="article_empty"))
        with self.assertRaisesRegex(ValueError, "decision mismatch"):
            self.generate()
        write_record(bad, original)
        write_record(good, dict(read_record(good), response=original["response"]))
        with self.assertRaisesRegex(ValueError, "decision mismatch"):
            self.generate()
        write_record(good, dict(read_record(good), state="failed", error={}))
        with self.assertRaisesRegex(ValueError, "transport attempt"):
            self.generate()

    def test_extra_attempt_after_success_is_invalid(self):
        self.load()
        self.generate(SUMMARY, GOOD)
        path = self.attempts("article")[0]
        write_record(path.with_name("attempt-000002.json"), dict(read_record(path), attempt=2))
        with self.assertRaisesRegex(ValueError, "Inconsistent attempt journal"):
            self.generate()

    def test_materialized_screen_is_used_for_receipt_and_resume(self):
        prospective(self.checkout, "refresh-base")
        self.load()
        short = "Краткое задание без меток."
        row = self.generate(short, GOOD)
        self.assertEqual(row["summary_screening"]["admission"], "entire_request_within_cap")
        self.assertEqual(self.generate(), row)

    def test_two_turn_author_retries_only_rejected_part(self):
        serial_writing(self.checkout)
        self.load()
        row = self.generate(SUMMARY, BAD, "Начало.", BAD, "Конец.")
        self.assertEqual(row["article"], "Начало. Конец.")
        self.assertEqual([s for s, _ in self.script.calls],
                         ["summary", "opening", "opening", "article", "article"])
        self.assertEqual(read_record(self.attempts("opening")[0])["reason"],
                         "opening_markdown_heading")
        self.assertEqual(self.generate(), row)

    def test_long_retry_after_and_fatal_errors_still_stop(self):
        self.load()
        error = self.runner.RequestFailure("rate", retryable=True, retry_after=61)
        with self.assertRaisesRegex(RuntimeError, "Retry-After"):
            self.generate(error)
        with self.assertRaisesRegex(RuntimeError, "Generation failed"):
            self.generate(self.runner.RequestFailure("permanent"))
        self.assertEqual(len(self.attempts("summary")), 2)

    def test_install_refuses_source_tree_repeats_and_incompatible_code(self):
        with self.assertRaisesRegex(ValueError, "isolated checkout"):
            install(ROOT)
        runner = self.generation / "runner.py"
        original = runner.read_bytes()
        broken = original.replace(b"job.prepare()", b"job.other()")
        runner.write_bytes(broken)
        with self.assertRaisesRegex(ValueError, "Unexpected base version"):
            install(self.checkout)
        self.assertEqual(runner.read_bytes(), broken)
        self.assertFalse((self.generation / "replay_quality.py").exists())
        runner.write_bytes(original)
        self.load()
        with self.assertRaisesRegex(ValueError, "isolated checkout"):
            install(self.checkout)


if __name__ == "__main__":
    unittest.main()
