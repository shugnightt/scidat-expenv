"""Offline tests of the word indices and a complete synthetic delivery journal."""
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from generation import runner
from generation.protocol import ANSWER_LIMIT
from generation.records import digest, read_record, save, write_record
from generation.transport import RequestFailure
from pipeline.io import hexdigest
from series import quality as q


def _windows(tokens, n):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]


def _positions(g, n, *others):
    allowed = set(_windows(others[0], n))
    for text in others[1:]:
        allowed.intersection_update(_windows(text, n))
    return len({p for i, t in enumerate(_windows(g, n)) if t in allowed for p in range(i, i+n)})


class WordIndexTests(unittest.TestCase):
    def test_exact_against_exhaustive(self):
        rng = random.Random(527)
        for _ in range(120):
            def sample():
                return rng.choices("abc", k=rng.randrange(26))
            h, c, p, g = sample(), sample(), sample(), sample()
            measured = q._matches(h, c, p, g)
            for n in q.LEVELS:
                self.assertEqual(measured["coverage"][str(n)], _positions(g, n, h))
                self.assertEqual(measured["content_coverage"][str(n)], _positions(g, n, h, c))
                self.assertEqual(measured["profile_coverage"][str(n)], _positions(g, n, h, p))
            repeat = disjoint = common = 0
            for i, t in enumerate(g):
                for j, u in enumerate(h):
                    k = 0
                    while i+k < len(g) and j+k < len(h) and g[i+k] == h[j+k]:
                        k += 1
                    common = max(common, k)
                for j in range(i):
                    k = 0
                    while i+k < len(g) and g[i+k] == g[j+k]:
                        k += 1
                    repeat = max(repeat, k)
                    disjoint = max(disjoint, min(i-j, k))
            self.assertEqual((measured["repeat"], measured["repeat_disjoint"], measured["longest"]),
                             (repeat, disjoint, common))

    def test_shared_path_and_overlapping_windows(self):
        # A match in a separate part of the note does not prove a joint path.
        source = list(range(65))
        target = source[:40] + ["gap"] + source[15:]
        content = source[:3] + ["gap"] + source[16:55]
        profile = source[35:]
        measured = q._matches(source, content, profile, target)
        self.assertEqual((measured["longest"], measured["content"], measured["profile"]), (50, 39, 30))
        self.assertEqual(measured["coverage"]["30"], 90)
        self.assertEqual(measured["coverage"]["50"], 50)
        for n in q.LEVELS:
            for key, docs in [("coverage", [source]), ("content_coverage", [source, content]),
                              ("profile_coverage", [source, profile])]:
                self.assertEqual(measured[key][str(n)], _positions(target, n, *docs))

    def test_disjoint_repetition_is_a_different_statistic(self):
        self.assertEqual(q._Index(["a"] * 51 + list(range(49))).repetitions(), (50, 25))
        self.assertEqual(q._Index(["a"] * 100).repetitions(), (99, 50))

    def test_nfkc_is_separate(self):
        result = q._compare("Ａ B C d", "A B c D", "other", "a, b! C D")
        self.assertEqual(result["casefold"]["coverage"]["4"], 0)
        self.assertEqual(result["nfkc_casefold"]["coverage"]["4"], 4)
        self.assertFalse(result["nfkc_tokens_equal"])

    def test_sentences_both_directions_and_gaps(self):
        h = "Heading. A b c d. E f g h"
        g = "e f g h. a b c d middle"
        bounds = {hexdigest(h.encode()): [[0, 8], [9, 17], [18, len(h)]],
                  hexdigest(g.encode()): [[0, 8], [9, len(g)]]}
        result = q._compare(h, "", "", g, bounds)["passages"]
        self.assertEqual(result["source_units"]["complete"], 2)
        self.assertEqual(result["target_units"]["complete"], 1)
        self.assertTrue(result["both_available"])
        self.assertFalse(result["near_checked"])
        del bounds[hexdigest(g.encode())]
        partial = q._compare(h, "", "", g, bounds)["passages"]
        self.assertIsNone(partial["target_units"])
        self.assertFalse(partial["both_available"])
        bounds[hexdigest(h.encode())].pop()
        with self.assertRaisesRegex(ValueError, "incomplete sentence"):
            q._compare(h, "", "", g, bounds)

    def test_near_against_exhaustive_edit_distance(self):
        def distance(a, b):
            matrix = [[i+j for j in range(len(b)+1)] for i in range(len(a)+1)]
            for i, t in enumerate(a, 1):
                for j, u in enumerate(b, 1):
                    matrix[i][j] = min(matrix[i-1][j]+1, matrix[i][j-1]+1,
                                       matrix[i-1][j-1]+int(t != u))
            return matrix[-1][-1]

        rng = random.Random(73546)
        for _ in range(60):
            h = tuple(rng.choices("abcdefg", k=14))
            v = list(h[2:])
            for _ in range(rng.randrange(1, 6)):
                i = rng.randrange(len(v))
                v[i:i+rng.randrange(2)] = ["z"] * rng.randrange(2)
            g = ("start", *v, "end")
            hit = q._near(h, g)
            exhaustive = any(distance(h[i:i+12], g[j:j+n]) <= 2
                             for i in range(len(h)-11) for n in range(10, 15) for j in range(len(g)-n+1))
            self.assertEqual(bool(hit), exhaustive)
            if hit:
                i, j = hit["h"], hit["g"]
                self.assertEqual(hit["edits"], distance(h[i:i+12], g[j:j+hit["g_words"]]))
                self.assertLessEqual(hit["edits"], 2)

    def test_near_only_when_no_direct_signal(self):
        h, g = "a b c d e f g h i j k l", "a b c d X f g h Y j k l"
        data = q._compare(h, "", "", g)["passages"]
        self.assertEqual(data["near_only"]["edits"], 2)
        self.assertFalse(data["both_available"])
        bounds = {hexdigest(h.encode()): [[0, 7], [8, len(h)]]}
        self.assertFalse(q._compare(h, "", "", g, bounds)["passages"]["near_checked"])
        self.assertFalse(q._compare(h, "", "", h)["passages"]["near_checked"])

    def test_boundary_hash(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            key = hexdigest(b"some words")
            payload = dict(text_sha256=key, method_sha256="method", spans=[[0, 10]])
            file = path / "sentence-boundaries" / (digest(["method", key]) + ".json")
            save(file, dict(payload, payload_sha256=digest(payload)))
            self.assertEqual(q._boundaries(path)[key], [[0, 10]])
            save(file, dict(payload, payload_sha256="corrupt"))
            with self.assertRaisesRegex(ValueError, "sentence checkpoint"):
                q._boundaries(path)

    def test_delivery_subtypes(self):
        self.assertEqual(q._detail("layout_or_empty", "abc" + chr(96)), "backtick")
        self.assertEqual(q._detail("layout_or_empty", "abc *xyz*"), "star_span")
        for text, expected in [
                ("answer", "no_tags"), ("<profile>abc</profile>", "tag_structure"),
                ("<content> </content><profile>d</profile>", "empty_tag"),
                ("note <content>a</content><profile>d</profile>", "additional_text")]:
            self.assertEqual(q._detail("summary_blocks_invalid", text), expected)


class JournalTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.result = Path(tmp.name)
        self.documents = []
        for lang, word in (("ru", "Слово"), ("en", "Word")):
            text = " ".join(f"{word}{i}" for i in range(100))
            doc = dict(source_id=lang, lang=lang, text=text, path=f"{lang}.txt",
                       sha256=hexdigest(text.encode()))
            self.documents.append(doc)
            path = self.result / "input" / doc["path"]
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(text.encode())

    def _run(self, replacements=None):
        from pipeline.iteration import corpus
        original = runner.consume

        def fake(transport, payload, doc, stage, counters, *args):
            queue = (replacements or {}).get((doc["lang"], stage), [])
            if not queue:
                return original(transport, payload, doc, stage, counters, *args)
            with counters.track("requests"):
                text = queue.pop(0)
                if text is None:
                    raise RequestFailure("stream_idle", retryable=True)
                return dict(raw=text, meta=dict(finish_reason="stop", model="synthetic"))

        with patch("generation.runner.consume", side_effect=fake), patch(
                "generation.runner.retry_delay", return_value=0), patch(
                "generation.runner.Redup", side_effect=AssertionError("network forbidden")):
            generated = runner.generate(self.documents, self.result / "generation", {},
                                        progress=lambda *args, **kw: None, synthetic=True)
        corpus(self.result, self.documents, generated)
        rows = q.audit(self.result)
        self.assertEqual(json.loads(json.dumps(rows, allow_nan=False)), rows)
        return rows

    def test_success_and_selected_only(self):
        rows = self._run()
        self.assertTrue(all(r["status"] == "ok" for r in rows))
        fragment = q.html(rows, {"ru"})
        self.assertIn("В итоговый состав вошло 1 из 2", fragment)
        self.assertIn("RU · проверено 1 из 1", fragment)
        self.assertIn("EN · проверено 0 из 0", fragment)
        self.assertNotIn("Word27", json.dumps(rows, ensure_ascii=False))
        self.assertNotIn("Слово27", fragment)
        with self.assertRaises(ValueError):
            q.html(rows, {"unknown"})

    def test_source_30_via_profile_retry_and_network(self):
        h = self.documents[1]["text"].split()
        content = " ".join(h[:29])
        quote = " ".join(h[30:60])
        brief = f"<content>{content}</content><profile>{quote}</profile>"
        rows = self._run({("en", "summary"): [brief], ("en", "article"): [None, quote, content]})
        a = rows[1]["attempts"]
        self.assertEqual([x["state"] for x in a], ["succeeded", "failed", "rejected", "succeeded"])
        self.assertEqual((a[2]["reason"], a[2]["detail"]), ("source_30", "profile"))
        self.assertEqual(a[3]["casefold"]["longest"], 29)
        self.assertEqual(a[3]["answer"], 2)
        self.assertIn("Только Profile", q.html(rows, {"ru", "en"}))

    def test_exhaustion_and_partial_visibility(self):
        rows = self._run({("ru", "summary"): ["broken"] * ANSWER_LIMIT,
                          ("en", "article"): [""] * ANSWER_LIMIT})
        self.assertEqual(len(rows[0]["attempts"]), 11)
        self.assertEqual(rows[1]["reason"], "delivery_exhausted_article_11_article_empty")
        fragment = q.html(rows, set())
        self.assertIn("EN · проверено 0 из 11", fragment)
        self.assertIn("Нет нужных тегов", fragment)

    def test_checkpoint_tampering(self):
        self._run()
        path = self.result / "generation/documents" / hexdigest(b"ru") / "article/attempt-000001.json"
        row = read_record(path)
        row.update(reason="source_30", state="rejected")
        write_record(path, row)
        with self.assertRaisesRegex(ValueError, "admission mismatch"):
            q.audit(self.result)
