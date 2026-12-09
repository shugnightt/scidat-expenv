from contextlib import contextmanager
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from pipeline.io import read
from transforms import original_spans, prepare, shuffle, substitute
from transforms.sat import ASSETS, asset_dir, verify_install


class TransformTest(unittest.TestCase):
    def test_boundary_projection_roundtrip(self):
        parts = ["  In 3.14 units!\n\t", "«Другая фраза?»  ", "Next.\n"]
        source = "".join(parts)
        spans = original_spans(source, parts)
        self.assertEqual([source[a:b] for a, b in spans], ["In 3.14 units!", "«Другая фраза?»", "Next."])
        self.assertEqual(shuffle(source, spans, 0, random.Random(8))[0], source)
        self.assertEqual(shuffle(source, spans, 1, random.Random(8))[0], '  Next.\n\t«Другая фраза?»  In 3.14 units!\n')
        self.assertEqual(substitute("  Word,\tword!  ", 1, random.Random(1), lambda w: ("term",))[0],
                         "  Term,\tterm!  ")

    def test_unicode_and_truncated_response(self):
        parts = ["\u00a0", " И\u0306.📚 ", "  Second.\r\n", " "]
        text = "".join(parts)
        self.assertEqual([text[a:b] for a, b in original_spans(text, parts)], ["И\u0306.📚", "Second."])
        with self.assertRaisesRegex(ValueError, "dropped"):
            original_spans(text, parts[:-1])
        with self.assertRaisesRegex(ValueError, "changed"):
            original_spans(text, ["И.📚 ", *parts[2:]])
        self.assertEqual(original_spans("\t ", ["\t "]), [])

    def test_single_model_for_both_languages_and_parent_reuse(self):
        samples = [dict(source_id="a", lang="en", origin="human", text="First. Second."),
                   dict(source_id="б", lang="ru", origin="human", text="Первое. Второе.")]
        cfg = read(Path(__file__).with_name("defaults.json"))
        opens = []
        @contextmanager
        def loaded(device, *, profile):
            opens.append(device)
            yield lambda text: [text[:text.index(" ") + 1], text[text.index(" ") + 1:]]
            opens.append("closed")
        def dictionary(word):
            return (word + "x",)
        dictionary.first_lemma = lambda w: w + "x"
        with tempfile.TemporaryDirectory() as tmp, patch("transforms.segmenter", loaded), \
                patch("transforms.runtime_identity", return_value={"device": "cpu"}), \
                patch("transforms.checked"), patch("transforms.lookup", return_value=dictionary):
            parent = Path(tmp) / "parent"
            child = Path(tmp) / "child"
            options = dict(progress=lambda *args, **kw: None)
            first = prepare(samples, parent, cfg, **options)
            self.assertEqual(opens, ["cpu", "closed"])
            self.assertEqual(first[samples[1]["source_id"], "human"]["sentence_count"], 2)
            self.assertEqual(prepare(samples, child, cfg, previous=parent, **options), first)
            self.assertEqual(opens, ["cpu", "closed"])
            self.assertEqual(len(list((child / "transformations").glob("*.json"))), 2)
            checkpoint = next((child / "transformations").glob("*.json"))
            row = read(checkpoint)
            row["perturbed"] = "corrupt"
            checkpoint.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Повреждена"):
                prepare(samples, child, cfg, previous=parent, **options)
            changed = prepare(samples, Path(tmp)/"changed", {**cfg, "seed": 7}, previous=parent, **options)
            self.assertNotEqual(changed["a", "human"]["signature"], first["a", "human"]["signature"])
            self.assertEqual(opens.count("cpu"), 1)

    def test_asset_and_tokenizer_integrity(self):
        from hashlib import sha256
        from copy import deepcopy
        lock = deepcopy(ASSETS)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for asset in lock["assets"]:
                destination = asset_dir(root, asset)
                destination.mkdir(parents=True)
                for name, desc in asset["files"].items():
                    data = name.encode("utf8")
                    (destination / name).write_bytes(data)
                    desc.update(bytes=len(data), sha256=sha256(data).hexdigest())
            with patch("transforms.sat.ASSETS", lock), patch("transforms.sat.version", return_value=lock["wtpsplit"]):
                self.assertEqual(verify_install(root), lock)
                (destination / "tokenizer.json").write_bytes(b"x" * len("tokenizer.json"))
                with self.assertRaisesRegex(ValueError, "tokenizer.json"):
                    verify_install(root)


if __name__ == "__main__":
    unittest.main()
