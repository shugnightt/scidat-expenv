"""Synthetic, offline release fixtures for the supplementary English readers."""

import csv
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from research_protocol import supplementary_sources as src


class SupplementarySources(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def read(self, slug, split, source=None):
        self.audit = {}
        rows = list(src.records(slug, source or self.root, audit=self.audit))
        self.assertEqual({r["label"] for r in rows}, {"human", "machine"})
        self.assertEqual(len(rows), len({r["id"] for r in rows}))
        self.assertEqual(self.audit["human"] + self.audit["machine"], len(rows))
        for r in rows:
            self.assertEqual((r["language"], r["split"]), ("en", split))
            for k in ("id", "domain", "generator", "source_group_id", "text"):
                self.assertTrue(r[k])
        return rows

    def test_ghostbuster_tree_and_codeload_are_equivalent(self):
        docs = {f"{d}/{role}/" + ("topic/" if d == "reuter" else "") + "01.txt": b"same\r\n text "
                for d in ("essay", "reuter", "wp") for role in ("human", "gpt")}
        for path in ("essay/gpt/logprobs_babbage/01.txt", "essay/gpt/prompts.txt",
                     "reuter/gpt/headlines/01.txt", "reuter/gpt/topic/headlines.txt",
                     "wp/gpt_prompt1/01.txt", "wp/gpt/sub/01.txt", "wp/claude/01.txt"):
            docs[path] = b"service or another model"
        tree = self.root / "tree"
        archive = self.root / "ghostbuster.zip"
        with ZipFile(archive, "w") as z:
            for path, data in docs.items():
                (tree / path).parent.mkdir(parents=True, exist_ok=True)
                (tree / path).write_bytes(data)
                z.writestr("ghostbuster-data-abcdef/" + path, data)
        rows = self.read("ghostbuster", "unspecified", tree)
        self.assertEqual(rows, self.read("ghostbuster", "unspecified", archive))
        self.assertEqual(rows, self.read("ghostbuster", "unspecified"))
        self.assertEqual(len(rows), 6)
        self.assertEqual({r["text"] for r in rows}, {"same\r\n text "})
        self.assertEqual(len({r["source_group_id"] for r in rows}), 3)
        self.assertEqual({r["generator"] for r in rows}, {"human", "gpt"})

    def test_ghostbuster_invalid_or_incomplete_archive(self):
        path = self.root / "g.zip"
        for entry in ("../essay/gpt/1.txt", "essay/gpt/1.txt"):
            with ZipFile(path, "w") as z:
                z.writestr("ghostbuster-data-sha/" + entry, "dummy")
            with self.assertRaises(ValueError):
                list(src.records("ghostbuster", path))

    def test_mgtbench_all_columns_and_domains(self):
        cols = ["human", "ChatGLM", "Dolly", "ChatGPT-turbo", "GPT4All", "StableLM", "Claude", "ChatGPT"]
        for d in ("WP", "Reuters", "Essay"):
            with (self.root / (d + "_LLMs.csv")).open("w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerows([cols, ["a,\r\nb" for _ in cols]])
        rows = self.read("mgtbench", "unspecified")
        self.assertEqual(len(rows), 24)
        self.assertEqual({r["generator"] for r in rows}, set(cols))
        self.assertEqual({r["text"] for r in rows}, {"a,\r\nb"})
        self.assertEqual({r["source_group_id"] for r in rows}, {"WP/0", "Essay/0", "Reuters/0"})
        (self.root / "WP_LLMs.csv").write_text("human,ChatGPT\na,b\n")
        with self.assertRaisesRegex(ValueError, "column"):
            list(src.records("mgtbench", self.root))

    def make_m4(self):
        folder = self.root / "data"
        folder.mkdir()
        for domain in ("arxiv", "peerread", "wikipedia", "wikihow", "reddit"):
            for model in ("bloomz", "chatgpt", "cohere", "dolly2", "davinci"):
                rows = [{"human_text": "shared", "machine_text": model}]
                if model == "bloomz":
                    if domain == "peerread":
                        rows = [{"id": "p1", "human_reviews": ["a", "b"], "bloom_reviews": ["c", "d", "e"]}]
                    elif domain == "arxiv":
                        rows = [{"abstract": "shared", "machine_text": "m"}, {"answer": "unknown schema"}]
                    else:
                        rows = [{"text": "shared", "machine_text": ["m", None]}]
                (folder / f"{domain}_{model}.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        return folder

    def test_m4_real_layouts_keep_document_groups(self):
        self.make_m4()
        rows = self.read("m4", "unspecified")
        self.assertEqual(len(rows), 53)
        self.assertEqual(self.audit["arxiv_bloomz.jsonl"]["excluded_unrecognized_fields"], 1)
        self.assertEqual(self.audit["reddit_bloomz.jsonl"]["excluded_empty_or_nontext_machine"], 1)
        reviews = [r for r in rows if r["id"].startswith("peerread_bloomz.jsonl:")]
        self.assertEqual([r["text"] for r in reviews], list("abcde"))
        self.assertEqual(len({r["source_group_id"] for r in reviews}), 1)
        self.assertEqual(len({r["source_group_id"] for r in rows if r["domain"] == "arxiv"}), 1)
        self.assertEqual(len({r["source_group_id"] for r in rows}), 6)
        self.assertIn("dolly", {r["generator"] for r in rows})

    def test_m4_required_cells_and_ambiguity(self):
        folder = self.make_m4()
        (folder / "arxiv_dolly.jsonl").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            list(src.records("m4", folder))
        with self.assertRaisesRegex(FileNotFoundError, "Missing M4"):
            list(src.records("m4", self.root / "missing"))

    def pan(self, machine_id):
        path = self.root / (src.PAN_TOP + ".zip")
        with ZipFile(path, "w") as z:
            for member, identity in (("human", "articles-cleaned-truncated/topic/a"), ("machines/m", machine_id)):
                z.writestr(f"{src.PAN_TOP}/{member}.jsonl", json.dumps(dict(id=identity, text="word")))
        digest = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
        return patch.object(src, "PAN_MD5", digest)

    def test_pan24_bootstrap_identity_and_digest(self):
        with self.pan("m/topic/a"):
            rows = self.read("pan24", "bootstrap")
            self.assertEqual({r["source_group_id"] for r in rows}, {"topic/a"})
            self.assertEqual({r["generator"] for r in rows}, {"human", "m"})
        with self.assertRaisesRegex(ValueError, "MD5"):
            list(src.records("pan24", self.root))
        with self.pan("other/topic/a"), self.assertRaisesRegex(ValueError, "ID"):
            list(src.records("pan24", self.root))

    def test_dagpap22_train_only_no_inferred_label(self):
        path = self.root / "train.csv"
        (self.root / "test.csv").write_text("id,text\n3,unlabeled\n")
        path.write_text("id,text,fake\n1,p,0\n2,q,1\n", encoding="utf-8-sig")
        rows = self.read("dagpap22", "train")
        self.assertEqual([(r["id"], r["generator"]) for r in rows], [("train.csv:1", "human"), ("train.csv:2", "fake")])
        for data in ("1,q,1", "2,q,", "2,q,2", ",q,1"):
            path.write_text("id,text,fake\n1,p,0\n" + data)
            with self.assertRaises(ValueError):
                list(src.records("dagpap22", self.root))

    def test_dagpap22_without_native_id_binds_record_to_file(self):
        path = self.root / "train.csv"
        path.write_bytes(b'text,fake\n"p\np",0\nq,1\n')
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = self.read("dagpap22", "train")
        self.assertEqual(self.audit["file_bound_ids"], 2)
        self.assertEqual(rows[1]["id"], f"train.csv:sha256:{sha}:row:2")
        self.assertEqual(rows[1]["id"], rows[1]["source_group_id"])


if __name__ == "__main__":
    unittest.main()
