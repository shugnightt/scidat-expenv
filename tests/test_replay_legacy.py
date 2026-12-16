import unittest

from generation.protocol import parameters
from generation.screening import SUMMARY_TOO_LONG, summary_length_screening
from pipeline.io import canonical, hexdigest, read
from research_protocol.replay_legacy import ALIASES, ARMS, TEMPLATES, TEMPLATES_SHA256


class LegacyReplay(unittest.TestCase):
    def test_inventory_and_identity(self):
        pairs = read(TEMPLATES)
        self.assertEqual(hexdigest(canonical(pairs)), TEMPLATES_SHA256)
        self.assertEqual(set(ARMS), {f"v{i:02}" for i in range(1, 9)})
        self.assertEqual(ALIASES, {})
        for key, arm in ARMS.items():
            self.assertEqual(set(pairs[key]), {"id", "pair_sha256", "summary", "article"})
            self.assertRegex(pairs[key]["pair_sha256"], "^[0-9a-f]{64}$")
            self.assertEqual(set(arm), {"first", "writer", "note", "kind", "summary", "article"})
            self.assertEqual((arm["first"], arm["writer"], arm["kind"]), ("max", "max", "summary"))
            self.assertTrue(arm["note"].isascii())
            for stage in ("summary", "article"):
                self.assertEqual(arm[stage], {lg: pairs[key][stage] for lg in ("ru", "en")})
                self.assertIsNot(arm[stage]["ru"], arm[stage]["en"])
                self.assertEqual(set(pairs[key][stage]), {"system", "text"})
                self.assertEqual(pairs[key][stage]["system"], "")

    def test_shared_stages_are_distinct_pairs(self):
        for stage, a, b in [("summary", "v02", "v03"), ("article", "v03", "v04"),
                            ("summary", "v04", "v05"), ("article", "v05", "v06"),
                            ("article", "v07", "v08")]:
            self.assertEqual(ARMS[a][stage], ARMS[b][stage])
            other = "summary" if stage == "article" else "article"
            self.assertNotEqual(ARMS[a][other], ARMS[b][other])

    def test_messages_and_historical_screening(self):
        for key, arm in ARMS.items():
            for lang in ("ru", "en"):
                with self.subTest(key=key, lang=lang):
                    source = dict(lang=lang, text="Synthetic {text}  " * 24)
                    args = parameters(source)
                    prompt = arm["summary"][lang]["text"].format(**args)
                    self.assertIn(f"на {lang} языке", prompt)
                    self.assertIn("Содержание:", prompt)
                    self.assertIn("Профиль:", prompt)
                    self.assertIn(str(round(len(" ".join(source["text"].split())) * 0.30)), prompt)
                    self.assertTrue(prompt.endswith(source["text"]))
                    brief = "Содержание: " + ("Пример" if lang == "ru" else "Example") + " Профиль: A"
                    self.assertIsNone(summary_length_screening(source["text"], brief)["reason"])
                    long = "Содержание: " + source["text"] + " Профиль: A"
                    self.assertEqual(summary_length_screening(source["text"], long)["reason"],
                                     SUMMARY_TOO_LONG)
                    response = arm["article"][lang]["text"].format(**parameters(source, brief))
                    self.assertIn(f"на {lang} языке", response)
                    self.assertIn(str(len(source["text"])), response)
                    self.assertTrue(response.endswith(brief))
                    self.assertNotIn(source["text"], response)


if __name__ == "__main__":
    unittest.main()
