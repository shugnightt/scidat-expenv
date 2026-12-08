import csv
import json
import pickle
import tempfile
import unittest
from pathlib import Path

from research_reproduction import data_a


class FirstTenReadersTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def csv(self, name, columns, rows, sep=","):
        with (self.root / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter=sep)
            writer.writerow(columns)
            writer.writerows(rows)

    def jsonl(self, name, *rows):
        (self.root / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def records(self, slug):
        return list(data_a.iter_records(slug, self.root))

    def test_openai_original_test_requires_all_four_sizes(self):
        self.jsonl("webtext.test.jsonl", {"id": 0, "text": " original\n "})
        with self.assertRaises(FileNotFoundError):
            self.records("gpt2")
        for model in ["small-117M", "medium-345M", "large-762M", "xl-1542M"]:
            self.jsonl(f"{model}.test.jsonl", {"id": 0, "text": model})
        self.jsonl("small-117M-k40.test.jsonl", {"id": 0, "text": "different experiment"})
        docs = self.records("gpt2")
        self.assertEqual(len({d["id"] for d in docs}), 5)
        self.assertEqual([d["label"] for d in docs], ["human"] + ["machine"]*4)
        self.assertEqual(docs[0]["text"], " original\n ")

    def test_hc3_excludes_question_and_separates_raw_pool(self):
        self.jsonl("all.jsonl", {"question": "exclude", "source": "finance",
                                  "human_answers": ["one", "two"], "chatgpt_answers": ["three"]})
        self.assertEqual([r["split"] for r in self.records("hc3")], ["unspecified"]*3)
        self.csv("en_test.csv", ["question", "answer", "label"], [["exclude", "keep", 1]])
        with self.assertRaisesRegex(ValueError, "choose"):
            self.records("hc3")
        (self.root / "all.jsonl").unlink()
        r, = self.records("hc3")
        self.assertEqual((r["text"], r["label"], r["split"]), ("keep", "machine", "test"))

    def test_ghostbuster_skips_logprob_files_preserves_domains(self):
        for domain in ("essay", "reuter", "wp"):
            for generator in ("human", "gpt", "claude", "gpt_prompt1", "gpt_prompt2", "gpt_writing", "gpt_semantic"):
                base = self.root / domain / generator
                (base / "logprobs").mkdir(parents=True)
                (base / "1.txt").write_text("full text", encoding="utf8")
                (base / "logprobs/1-ada.txt").write_text("discard", encoding="utf8")
        docs = self.records("ghostbuster")
        self.assertEqual(len(docs), 21)
        self.assertEqual(sum(r["label"] == "human" for r in docs), 3)
        self.assertTrue(all(r["split"] == "unspecified" and r["text"] == "full text" for r in docs))

    def test_mgtbench_wide_rows_do_not_duplicate_human_for_each_generator(self):
        cols = ["human", "ChatGLM", "Dolly", "ChatGPT-turbo", "GPT4All", "StableLM", "Claude", "ChatGPT"]
        for domain in ("Essay", "WP", "Reuters"):
            self.csv(f"{domain}_LLMs.csv", cols, [cols])
        docs = self.records("mgtbench")
        self.assertEqual(len(docs), 24)
        self.assertEqual(sum(r["label"] == "human" for r in docs), 3)
        self.assertEqual({r["split"] for r in docs}, {"unspecified"})

    def test_mage_reversed_labels_and_separate_ood(self):
        self.csv("test.csv", ["text", "label", "src"], [["human\ntext", 1, "x_human"], ["model", 0, "x_llm"]])
        self.csv("test_ood_set_gpt.csv", ["text", "label", "src"], [["different trial", 0, "ood"]])
        self.assertEqual([(r["text"], r["label"]) for r in self.records("mage")],
                         [("human\ntext", "human"), ("model", "machine")])

    def test_m4_repeated_human_and_language_filter(self):
        for name, output in [("arxiv_chatGPT", "a"), ("arxiv_cohere", "b"), ("ruatd_chatGPT", "ru")]:
            self.jsonl(name + ".jsonl", {"human_text": ["shared"], "machine_text": output})
        docs = self.records("m4")
        self.assertEqual([r["text"] for r in docs], ["shared", "a", "b"])
        self.assertEqual([r["paired_human_ids"] for r in docs[1:]], [[docs[0]["id"]]]*2)
        self.assertTrue(all(r["split"] == "unspecified" for r in docs))

    def test_outfox_list_validation(self):
        for gen in ("chatgpt", "text_davinci_003", "flan_t5_xxl"):
            p = self.root / gen / "test"
            p.mkdir(parents=True)
            (p / "test_humans.pkl").write_bytes(pickle.dumps(["one"]))
            (p / "test_lms.pkl").write_bytes(pickle.dumps([" output  "]))
        docs = self.records("outfox")
        self.assertEqual(len(docs), 4)
        self.assertEqual(docs[0]["label"], "human")
        self.assertEqual([r["text"] for r in docs[1:]], [" output  "]*3)
        (p / "test_lms.pkl").write_bytes(pickle.dumps(ValueError))
        with self.assertRaisesRegex(ValueError, "opcode"):
            self.records("outfox")

    def test_tweepfake_retains_tweet_punctuation_and_rejects_bad_label(self):
        cols = ["text", "account.type", "class_type"]
        self.csv("test.csv", cols, [["@a; one!", "human", "human"], ["tweet", "bot", "rnn"]], ";")
        self.assertEqual([(r["label"], r["text"]) for r in self.records("tweepfake")],
                         [("human", "@a; one!"), ("machine", "tweet")])
        self.csv("test.csv", cols, [["x", "???", "rnn"]])
        with self.assertRaisesRegex(ValueError, "label"):
            self.records("tweepfake")

    def test_semeval_gold_join_by_id_and_independent_tracks(self):
        self.jsonl("subtaskA_multilingual.jsonl", {"id": 3, "text": "italiano", "language": "Italian"},
                   {"id": 2, "text": "unknown lang"})
        self.jsonl("subtaskA_multilingual_gold.jsonl", {"id": 2, "label": 0}, {"id": 3, "label": 1})
        self.jsonl("subtaskA_monolingual.jsonl", {"id": 3, "text": "hello", "label": 0})
        self.assertEqual([(r["label"], r["language"]) for r in self.records("semeval24-multi")],
                         [("machine", "it"), ("human", "und")])
        self.assertEqual(self.records("semeval24-mono")[0]["text"], "hello")
        self.jsonl("subtaskA_multilingual_gold.jsonl", {"id": 2, "label": 0}, {"id": 2, "label": 1})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.records("semeval24-multi")
