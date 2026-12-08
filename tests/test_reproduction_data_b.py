import csv
import json
import tempfile
import unittest
from pathlib import Path

from research_reproduction.data_b import CATALOG, iter_records


class SharedTaskReaders(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def jsonl(self, name, *rows):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def table(self, name, headers, rows, sep=","):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, delimiter=sep)
            writer.writerow(headers)
            writer.writerows(rows)

    def load(self, slug):
        return list(iter_records(slug, self.root))

    def test_trace_language_lines_and_classification_only(self):
        ai = {"lang": "eng", "label": "ai", "topic_id": "shared", "text": "  A\nB. "}
        self.jsonl("test.jsonl", dict(ai, lang="ru"), ai, dict(ai, label="human"))
        en, ru = self.load("llmtrace-en"), self.load("llmtrace-ru")
        self.assertEqual([(r["id"], r["language"], r["label"]) for r in en],
                         [("test.jsonl:2", "en", "machine"), ("test.jsonl:3", "en", "human")])
        self.assertEqual(en[0]["text"], ai["text"])
        self.assertEqual([r["language"] for r in ru], ["ru"])
        self.jsonl("test.jsonl", dict(ai, label="mixed"))
        with self.assertRaisesRegex(ValueError, "binary reference"):
            self.load("llmtrace-en")

    def test_ruatd_joins_by_id_and_preserves_val(self):
        self.table("test.csv", ["Id", "Text"], [(7, "первый"), (8, "второй")])
        self.table("val.csv", ["Id", "Text", "Class"], [(7, "другой", "M")])
        self.table("test_gold.csv", ["Id", "Class"], [(8, "M"), (7, "H")])
        rows = self.load("ruatd")
        self.assertEqual([(r["id"], r["split"], r["label"]) for r in rows],
                         [("7", "validation", "machine"), ("7", "test", "human"), ("8", "test", "machine")])
        self.table("test_gold.csv", ["Id", "Class"], [(8, "M"), (8, "H")])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.load("ruatd")
        self.table("test_gold.csv", ["Id", "Class"], [(8, "M")])
        with self.assertRaisesRegex(ValueError, "missing reference label"):
            self.load("ruatd")

    def test_dagpap_reference_required(self):
        self.table("test.csv", ["id", "text"], [(0, "Excerpt")])
        with self.assertRaisesRegex(ValueError, "test_gold"):
            self.load("dagpap22")
        self.table("test_gold.csv", ["id", "fake"], [(0, "1"), (1, "0")])
        with self.assertRaisesRegex(ValueError, "unmatched"):
            self.load("dagpap22")
        self.table("test_gold.csv", ["id", "fake"], [(0, "1")])
        self.assertEqual(self.load("dagpap22")[0]["label"], "machine")

    def test_pan_pair_reuse_never_supplies_document_level_test(self):
        self.jsonl("bootstrap/human.jsonl", {"id": "human/news/1", "text": "Article"})
        self.jsonl("main-test/dataset.jsonl", {"id": "p1", "text1": "Short", "text2": "A"},
                   {"id": "p2", "text1": "B", "text2": "Short, slightly longer."})
        self.jsonl("main-test/truth.jsonl", {"id": "p2", "is_human": 1}, {"id": "p1", "is_human": 0})
        rows = self.load("pan24")
        self.assertEqual([r["label"] for r in rows], ["human", "human", "machine", "machine", "human"])
        self.assertEqual({r["split"] for r in rows}, {"bootstrap", "test_pair_occurrence"})
        self.jsonl("main-test/truth.jsonl", {"id": "p2", "is_human": 1}, {"id": "p1", "is_human": .2})
        with self.assertRaisesRegex(ValueError, "binary gold"):
            self.load("pan24")

    def test_official_tsv_multiline_and_language_tracks(self):
        for code, slug in (("en", "autex23-eng"), ("es", "autex23-esp")):
            doc = f"{code}\t\n" + "x" * 140000
            self.table(f"data/test/subtask_1/{code}/test.tsv", ["id", "text", "label"],
                       [(3, doc, "human")], "\t")
            self.assertEqual(self.load(slug)[0]["text"], doc)
            self.assertEqual(self.load(slug)[0]["language"], code)
        self.table("data/subtask_1/test.tsv", ["id", "text", "language", "label"],
                   [(0, "T", "ca", "human"), (1, "U", "gl", "generated")], "\t")
        self.assertEqual([(r["language"], r["label"]) for r in self.load("iberautex")],
                         [("ca", "human"), ("gl", "machine")])

    def test_coling_gold_test_not_dev_and_preserved_unknown_language(self):
        row = {"id": "a", "label": 0, "text": "text"}
        self.jsonl("multilingual_dev.jsonl", dict(row, lang="de"))
        self.jsonl("test_set_multilingual_with_label.jsonl", dict(row, label=1))
        self.jsonl("test_set_en_with_label.jsonl", row)
        self.assertEqual([(r["split"], r["language"], r["label"]) for r in self.load("mgt1-multi")],
                         [("validation", "de", "human"), ("test", "und", "machine")])
        self.assertEqual(self.load("mgt1-mono")[0]["language"], "en")
        self.jsonl("test_set_en_with_label.jsonl", dict(row, lang="it"))
        with self.assertRaisesRegex(ValueError, "non-English"):
            self.load("mgt1-mono")

    def test_no_native_files_never_reports_empty_corpus(self):
        for slug in CATALOG:
            with self.subTest(slug=slug), self.assertRaises(FileNotFoundError):
                self.load(slug)
