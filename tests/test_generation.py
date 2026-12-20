"""No LLM, corpus or CUDA access. The production filters are active for every test."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from generation import runner
from generation.limits import effective, retry_delay
from generation.protocol import ANSWER_LIMIT, MODULE, PAIR_PATH, settings
from generation.records import digest, load, read_record, save, write_record
from generation.study_screening import admission, summary_length_screening
from generation.transport import RequestFailure
from generation.user19_quality import _article
from pipeline.io import filehash, hexdigest
from series.verify import preflight, verify_generation


def source(i=0, lang="en"):
    sentence = "The experimental observation number" if lang == "en" else "Наблюдение в эксперименте номер"
    text = " ".join(f"{sentence} {j}." for j in range(100)) + f" ({i})"
    return dict(source_id=f"doc-{i}", lang=lang, text=text, path=f"texts/{i}.txt",
                duplicate_group=str(i), sha256=hexdigest(text.encode()))


def sample_response(text, finish="stop"):
    return dict(raw=text, normalized=" ".join(text.split()), meta=dict(finish_reason=finish, model="synthetic"))


class Filters(unittest.TestCase):
    def test_exact_overlap_boundaries(self):
        for lang, token in [("ru", "Токен"), ("en", "Token")]:
            tokens = [token + str(i) for i in range(100)]
            doc = {"text": " ".join(tokens)}
            self.assertIsNone(_article(" ".join(tokens[:29]), lang, doc))
            self.assertEqual(_article(", ".join(tokens[:30]).upper(), lang, doc), "source_30")
            other = {"text": "unrelated"}
            self.assertIsNone(_article(" ".join(tokens[:49] * 2 + tokens[55:60]), lang, other))
            self.assertEqual(_article(" ".join(tokens[:50] * 2), lang, other), "repeated_passage")

    def test_summary_tags_limit_and_language(self):
        valid = "<content>abcdef</content><profile>unbounded profile</profile>"
        for size, summary, why in [
                (12, valid, None),
                (11, valid, "summary_content_exceeds_50_percent_of_source"),
                (12, valid + valid, "summary_blocks_invalid"),
                (12, "", "summary_blocks_invalid"),
                (12, valid.replace("abcdef", "текст"), "wrong_summary_language")]:
            self.assertEqual(admission("summary", sample_response(summary), dict(text="x"*size, lang="en"),
                                       summary_length_screening), why)

    def test_article_delivery(self):
        tests = [("", "article_empty"), ("А" * 50, "wrong_language"), ("a" * 39, "wrong_language"),
                 ("a" * 40, None), ("A"*40 + "А"*40, "wrong_language"),
                 ("<source>", "leaked_tags"), ("## Article", "article_markdown_heading"),
                 ("**bold**", "article_markdown_bold"), ("Here is the text:", "article_chat_wrapper"),
                 ("Title: test", "service"), ("*italic*", "layout_or_empty")]
        for text, why in tests:
            self.assertEqual(admission("article", sample_response(text), source(), summary_length_screening), why)

    def test_network_and_protocol(self):
        for bad in [{"concurrency": 21}, {"max_answers_per_stage": 12}, {"max_answers_per_stage": 6}]:
            with self.assertRaises(ValueError):
                settings(bad)
        cfg = settings({})
        self.assertEqual((cfg["concurrency"], cfg["max_attempts"], ANSWER_LIMIT), (20, 6, 11))
        self.assertEqual(effective(cfg)["idle_seconds"], 60)
        self.assertEqual([retry_delay(cfg, i, None) for i in range(1, 11)], [2, 4, 8, 16, 32, 60, 60, 60, 60, 60])
        self.assertIsNone(retry_delay(cfg, 1, 61))


class Delivery(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.result = Path(tmp.name)
        self.work = self.result / "generation"
        self.docs = [source()]
        self.stage = self.work / "documents" / hexdigest(self.docs[0]["source_id"].encode())
        self.run_queue = lambda: runner.generate(self.docs, self.work, {}, progress=lambda *a, **k: None,
                                                  synthetic=True)
        guard = patch("generation.runner.Redup", side_effect=AssertionError("network forbidden"))
        guard.start()
        self.addCleanup(guard.stop)

    def write_result(self, rows):
        from pipeline.iteration import corpus, snapshot
        paths = [PAIR_PATH, MODULE / "defaults.json", *MODULE.glob("*.py")]
        impl = {p.relative_to(MODULE.parent).as_posix(): filehash(p) for p in paths
                if not p.name.startswith("test_")}
        manifest = dict(schema_version=1, dataset_id="offline", count=len(self.docs),
                        documents=[{k: v for k, v in d.items() if k != "text"} for d in self.docs])
        cfg = dict(generation=settings({}))
        cond = dict(settings=cfg, settings_sha256=digest(cfg), dataset_id="offline", synthetic=True,
                    implementation=impl, dataset_manifest_sha256=digest(manifest))
        snapshot(self.result, cond, manifest, self.docs)
        corpus(self.result, self.docs, rows)

    def test_balanced_dry_run_resume_and_audit(self):
        self.docs = [source(i, "ru" if i % 2 else "en") for i in range(20)]
        self.assertEqual(preflight(self.docs), 40)
        rows = self.run_queue()
        self.assertTrue(runner.generation_complete(self.docs, rows))
        with patch("generation.runner.consume", side_effect=AssertionError("duplicate request")):
            self.assertEqual(self.run_queue(), rows)
        self.write_result(rows)
        report = verify_generation(self.result)
        self.assertEqual(report["attempts"], 40)
        self.assertEqual(report["usable"], {"ru": 10, "en": 10})
        self.assertLessEqual(report["peak"], 20)
        self.assertEqual(report["losses"], [])

    def simulate(self, bad, *, fail=0):
        """Keep the original SSE consumer for successful calls and count every attempt."""
        seen = Counter()
        actual = runner.consume

        def staged(transport, payload, doc, stage, counters, *args):
            seen[stage] += 1
            if stage == "article" and seen[stage] <= fail:
                with counters.track("requests"):
                    raise RequestFailure("stream_idle", retryable=True)
            index = seen[stage] - (fail if stage == "article" else 0)
            if index <= bad.get(stage, 0):
                with counters.track("requests"), counters.track("streams"):
                    return sample_response("**markdown**")
            return actual(transport, payload, doc, stage, counters, *args)

        with patch("generation.runner.consume", side_effect=staged), patch("generation.runner.retry_delay", return_value=0):
            return self.run_queue()

    def test_eleven_per_stage_separate_from_network_failures(self):
        rows = self.simulate({"summary": 10, "article": 10}, fail=2)
        self.write_result(rows)
        report = verify_generation(self.result)
        self.assertEqual(report["attempts"], 24)
        self.assertEqual(report["counts"]["article_failed"], 2)
        self.assertEqual(report["counts"]["summary_rejected"], 10)
        self.assertEqual(report["counts"]["article_rejected"], 10)
        self.assertEqual(report["usable"]["en"], 1)

    def test_content_retries_are_immediate_and_seed_is_frozen(self):
        requests = []
        original = runner.consume

        def replies(transport, payload, doc, stage, counters, *args):
            if stage == "article":
                requests.append((payload["seed"], digest(payload)))
                if len(requests) <= 10:
                    with counters.track("requests"), counters.track("streams"):
                        return sample_response("**markdown**" + ("\n" if len(requests) == 3 else ""))
            return original(transport, payload, doc, stage, counters, *args)

        with patch("generation.runner.consume", side_effect=replies), \
                patch("generation.runner.retry_delay", side_effect=AssertionError("unexpected backoff")):
            rows = self.run_queue()
        self.assertEqual(len(requests), 11)
        self.assertEqual(len(set(requests)), 1)
        self.assertEqual(requests[0][0], 42)
        self.assertEqual(rows[0]["status"], "ok")
        records = [read_record(f) for f in sorted((self.stage / "article").glob("attempt-*.json"))]
        self.assertIsNone(records[0]["duplicate_of_attempt"])
        self.assertEqual(records[1]["duplicate_of_attempt"], 1)
        self.assertIsNone(records[2]["duplicate_of_attempt"])
        self.assertEqual(records[2]["same_normalized_as_attempt"], 2)
        self.assertEqual(records[3]["duplicate_of_attempt"], 2)
        self.assertIsNone(records[-1]["same_normalized_as_attempt"])
        self.assertEqual(records[-1]["normalized_sha256"], hexdigest(rows[0]["article"].encode()))
        path = self.stage / "article/attempt-000002.json"
        write_record(path, {**records[1], "duplicate_of_attempt": None})
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            self.run_queue()

    def test_transport_still_uses_retry_after_and_preserves_duplicate_history(self):
        original = runner.consume
        sequence = iter(("bad", "offline", "bad", "ok"))

        def replies(transport, payload, doc, stage, counters, *args):
            if stage == "article":
                mode = next(sequence)
                if mode == "bad":
                    with counters.track("requests"), counters.track("streams"):
                        return sample_response("**invalid**")
                if mode == "offline":
                    with counters.track("requests"):
                        raise RequestFailure("http_response", retryable=True, status=429, retry_after=61)
            return original(transport, payload, doc, stage, counters, *args)

        with patch("generation.runner.consume", side_effect=replies), \
                patch("generation.runner.retry_delay", wraps=retry_delay) as delay:
            with self.assertRaisesRegex(RuntimeError, "Retry-After"):
                self.run_queue()
            delay.assert_called_once_with(settings({}), 1, 61)

        with patch("generation.runner.consume", side_effect=replies):
            rows = self.run_queue()
        self.assertEqual(rows[0]["status"], "ok")
        third = read_record(self.stage / "article/attempt-000003.json")
        self.assertEqual(third["duplicate_of_attempt"], 1)

    def exhausted(self, stage, cause):
        rows = self.simulate({stage: 11})
        self.assertTrue(runner.generation_complete(self.docs, rows))
        with patch("generation.runner.consume", side_effect=AssertionError("twelfth answer")):
            self.assertEqual(self.run_queue(), rows)
        self.write_result(rows)
        report = verify_generation(self.result)
        self.assertEqual(report["losses"][0]["reason"], f"delivery_exhausted_{stage}_11_{cause}")
        self.assertEqual(report["counts"][stage + "_rejected"], 11)
        self.assertFalse(any(report["usable"].values()))

    def test_summary_exhaustion(self):
        self.exhausted("summary", "summary_blocks_invalid")
        self.assertFalse((self.stage / "article").exists())

    def test_article_exhaustion(self):
        self.exhausted("article", "article_markdown_bold")

    def test_network_failure_keeps_successful_summary(self):
        with self.assertRaisesRegex(RuntimeError, "Generation failed"):
            self.simulate({}, fail=6)
        self.assertEqual(len(list((self.stage / "article").glob("attempt-*.json"))), 6)
        self.write_result(self.run_queue())
        report = verify_generation(self.result)
        self.assertEqual(report["counts"], {"summary_succeeded": 1, "article_failed": 6, "article_succeeded": 1})

    def test_interrupted_heartbeat_with_all_responses_saved(self):
        self.write_result(self.run_queue())
        path = next((self.work / "sessions").glob("*.json"))
        row = load(path)
        save(path, {**row, "status": "running", "attempts_started": 1, "active_requests": 1})
        with self.assertRaisesRegex(ValueError, "no complete session"):
            verify_generation(self.result)
        with patch("generation.runner.consume", side_effect=AssertionError("duplicate request")):
            self.write_result(self.run_queue())
        report = verify_generation(self.result)
        self.assertEqual(report["interrupted_sessions"], [row["session_id"]])
        self.assertFalse(report["peak_exact"])
        self.assertEqual(report["attempts"], 2)

    def test_missing_last_response_is_not_a_new_opportunity(self):
        self.write_result(self.run_queue())
        (self.stage / "article/attempt-000001.json").unlink()
        with patch("generation.runner.consume", side_effect=AssertionError("duplicate request")):
            with self.assertRaisesRegex(ValueError, "Incomplete session journal"):
                self.run_queue()

    def test_missing_summary_when_article_exists(self):
        self.write_result(self.run_queue())
        (self.stage / "summary/attempt-000001.json").unlink()
        path = next((self.work / "sessions").glob("*.json"))
        save(path, {**load(path), "status": "running", "attempts_started": 1})
        with patch("generation.runner.consume", side_effect=AssertionError("duplicate request")):
            with self.assertRaisesRegex(ValueError, "Article without a completed summary"):
                self.run_queue()

    def test_unresolved_request_is_never_reissued(self):
        self.write_result(self.run_queue())
        path = self.stage / "article/attempt-000001.json"
        entry = read_record(path)
        entry["state"] = "started"
        write_record(path, entry)
        with patch("generation.runner.consume", side_effect=AssertionError("unapproved request")):
            with self.assertRaisesRegex(ValueError, "Unresolved"):
                self.run_queue()
        with self.assertRaises(ValueError):
            verify_generation(self.result)

    def test_changed_request_even_with_recomputed_hash(self):
        self.write_result(self.run_queue())
        path = self.stage / "summary/request.json"
        entry = read_record(path)
        entry["payload"]["messages"][0]["role"] = "user"
        write_record(path, entry)
        with self.assertRaisesRegex(ValueError, "payload"):
            verify_generation(self.result)
        with self.assertRaisesRegex(ValueError, "request mismatch"):
            self.run_queue()

    def test_no_after_the_fact_edits(self):
        self.write_result(self.run_queue())
        (self.result / "corpus/doc-0.txt").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "published text"):
            verify_generation(self.result)

    def test_peak_or_session_mismatch(self):
        self.write_result(self.run_queue())
        path = next((self.work / "sessions").glob("*.json"))
        entry = load(path)
        for key, value in [("peak_active_requests", 21), ("attempts_started", 13), ("active_requests", 1)]:
            save(path, {**entry, key: value})
            with self.assertRaises(ValueError, msg=key):
                verify_generation(self.result)


if __name__ == "__main__":
    unittest.main()
