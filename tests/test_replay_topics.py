from hashlib import sha256
from string import Formatter
import unittest

from generation.screening import summary_length_screening
from research_protocol.replay_topics import ALIASES, ARMS


class TopicReplay(unittest.TestCase):
    def test_registered_comparisons(self):
        self.assertEqual(set(ARMS), {"v29", "v30", "v31", "v32"})
        self.assertEqual(ALIASES, {"v30b": "v30", "v32b": "v32", "v33": "v34"})
        self.assertFalse(ARMS.keys() & ALIASES.keys())
        for direct, staged in (("v29", "v30"), ("v31", "v32")):
            self.assertEqual(ARMS[direct]["kind"], "direct")
            self.assertNotIn("summary", ARMS[direct])
            self.assertEqual(ARMS[staged]["kind"], "summary")
            self.assertIn("summary", ARMS[staged])
            self.assertEqual(ARMS[direct]["article"], ARMS[staged]["article"])
            # Adding a common delivery instruction later must not mutate another arm.
            for lang in ("ru", "en"):
                self.assertIsNot(ARMS[direct]["article"][lang], ARMS[staged]["article"][lang])
        for lang in ("ru", "en"):
            a, b = [ARMS[key]["article"][lang] for key in ("v29", "v31")]
            self.assertEqual(a["text"], b["text"])
            self.assertNotEqual(a["system"], b["system"])
            s, t = [ARMS[key]["summary"][lang] for key in ("v30", "v32")]
            self.assertEqual(s["system"], t["system"])
            self.assertNotEqual(s["text"], t["text"])
            self.assertEqual(s["text"].split("\n\n")[2], t["text"].split("\n\n")[2])

    def test_quoted_russian_paragraphs(self):
        # SHA-256 of the UTF-8 quotations in direct-topic.md, lines 18–30,
        # excluding Markdown blockquote prefixes and the inferred input separator.
        expected = [
            "8b1b73abb5724f81f5a53df9e3245ee9509f1b2a6469eeb62e3beaffd487edec",
            "7df3510f90c1d48a258678840e4ba4b6fef3154ee894d3c59346392bc5dd5825",
            "6e473f7deb49c36a16c9e92e684e17a1a29446fd26a4d3219336ac7eb6973e80",
            "d3577eefe960d57226d4724b76f9c48f7be6dcdbe510726c57582505135862ca",
            "8908e035fc029913abcaa14e66a134dee999067d30c398a89ef01da97b7662ac",
            "63099d9ed1e76ffed51473d0980c93eed5472bff57b50753573a893e0cc87156",
        ]
        blocks = []
        for stage in ("article", "summary"):
            form = ARMS["v30"][stage]["ru"]
            blocks.append(form["system"])
            blocks.extend(form["text"].removesuffix("\n\n---\n{text}").split("\n\n"))
        self.assertEqual([sha256(value.encode()).hexdigest() for value in blocks], expected)

    def test_synthetic_messages(self):
        source = "unit {x} 18\n\n" * 50
        samples = {
            "ru": ("Содержание: Пример.", "Профиль: Заметка."),
            "en": ("Content: Example.", "Profile: Note."),
        }
        for name, arm in ARMS.items():
            self.assertEqual((arm["first"], arm["writer"]), ("low", "low"))
            for stage in ("summary", "article"):
                if stage not in arm:
                    continue
                self.assertEqual(set(arm[stage]), set(samples))
                for lang, labels in samples.items():
                    with self.subTest(name=name, stage=stage, lang=lang):
                        form = arm[stage][lang]
                        self.assertEqual(set(form), {"system", "text"})
                        self.assertTrue(form["system"])
                        self.assertNotIn("markdown", str(form).lower())
                        fields = [k for _, k, _, _ in Formatter().parse(form["text"]) if k is not None]
                        self.assertEqual(fields, ["text"] if stage == "summary" else ["words", "text"])
                        material = source
                        if stage == "summary":
                            for label in labels:
                                self.assertEqual(form["text"].count(label.split()[0]), 1)
                        elif arm["kind"] == "summary":
                            material = "\n\n".join(labels)
                            self.assertIsNone(summary_length_screening(source, material)["reason"])
                        rendered = form["text"].format(text=material, words=len(source.split()))
                        self.assertTrue(rendered.endswith("\n\n---\n" + material))
                        if material != source:
                            self.assertNotIn(source, rendered)
                        if stage == "article":
                            self.assertIn(str(len(source.split())), rendered)


if __name__ == "__main__":
    unittest.main()
