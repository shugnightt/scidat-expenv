import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from pipeline.io import read
from transforms import MODEL_TOKEN, prepare, segments, shuffle, substitute
from transforms.worker import aligned_tags


class TransformTest(unittest.TestCase):
    def test_boundary_projection_roundtrip(self):
        source = '  In 3.14 units!\n\t«Другая фраза?»  Next.\n'
        tokens = list(MODEL_TOKEN.finditer(source))
        tags = ["B-S" if m.group() in ("In", "Другая", "Next") else "O" for m in tokens]
        spans = segments(source, [m.span() for m in tokens], tags)
        self.assertEqual([source[a:b] for a,b in spans], ["In 3.14 units!", "«Другая фраза?»", "Next."])
        self.assertEqual(shuffle(source, spans, 0, random.Random(8))[0], source)
        self.assertEqual(shuffle(source, spans, 1, random.Random(8))[0], '  Next.\n\t«Другая фраза?»  In 3.14 units!\n')
        self.assertEqual(substitute("  Word,\tword!  ", 1, random.Random(1),
                                    lambda w: ("term",))[0], "  Term,\tterm!  ")

    def test_long_worker_input_has_no_dropped_tail(self):
        words = [str(i) for i in range(2600)]
        def predict(items):
            return ["B-S" if int(word) % 19 == 0 else "O" for word in items]
        self.assertEqual(aligned_tags(words, predict, lambda word: 2, 254, 48), predict(words))

    def test_verified_resume_without_worker(self):
        sample = dict(source_id="a", lang="en", origin="human", text="An article with several short words.")
        cfg = read(Path(__file__).with_name("defaults.json"))
        with tempfile.TemporaryDirectory() as tmp:
            args = ([sample], Path(tmp), cfg)
            kwargs = dict(synthetic=True, progress=lambda *args, **kw: None)
            first = prepare(*args, **kwargs)
            with patch("transforms.tagger", side_effect=AssertionError):
                self.assertEqual(prepare(*args, **kwargs), first)
            checkpoint = next((Path(tmp) / "transformations").glob("*.json"))
            row = read(checkpoint)
            row["perturbed"] = "corrupt"
            checkpoint.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare(*args, **kwargs)
