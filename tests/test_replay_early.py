"""Synthetic checks of the reconstructed V9–V16 templates and rendering rules."""
from string import Formatter
import unittest

from generation.screening import SUMMARY_TOO_LONG, summary_length_screening
from research_protocol.replay_early import ALIASES, ARMS, _glossary, parameters


def values(text, source, lang):
    return dict(text=text, language=lang, words=len(source.split()), source_length=len(source),
                content_label="Содержание", profile_label="Профиль",
                content_length_target=round(len(" ".join(source.split())) * .30))


def render(key, lang, source, notes=None):
    stage = "summary" if notes is None else "article"
    raw = source if notes is None else notes
    args = values(raw, source, lang)
    params = parameters(key, lang, stage, args, source)
    template = ARMS[ALIASES.get(key, key)][stage][lang]["text"]
    return template.format(**params)


class EarlyReplayTest(unittest.TestCase):
    def test_inventory_and_settings(self):
        self.assertEqual(ALIASES, {"v14": "v13"})
        self.assertFalse(ARMS.keys() & ALIASES.keys())
        self.assertEqual(ARMS.keys() | ALIASES.keys(), {f"v{k:02d}" for k in range(9, 17)})
        for key, arm in ARMS.items():
            first = "max" if key <= "v12" else "low"
            writer = "max" if key <= "v10" else "low"
            self.assertEqual((arm["first"], arm["writer"]), (first, writer))
            self.assertEqual(arm["kind"], "summary")
            self.assertIn("Reconstruction", arm["note"])
        for key in ("v10", "v11", "v12"):
            self.assertEqual(ARMS[key]["summary"], ARMS["v09"]["summary"])
        self.assertEqual(ARMS["v10"]["article"], ARMS["v11"]["article"])
        self.assertEqual(ARMS["v13"]["summary"]["ru"], ARMS["v15"]["summary"]["ru"])
        self.assertNotEqual(ARMS["v13"]["summary"]["en"], ARMS["v15"]["summary"]["en"])
        for stage in ("summary", "article"):
            self.assertEqual(ARMS["v15"][stage], ARMS["v16"][stage])

    def test_fields_and_screens(self):
        source = "{literal-unseen} " + "x " * 120
        allowed = set(values("", source, "ru"))
        for key, arm in ARMS.items():
            for stage in ("summary", "article"):
                self.assertEqual(set(arm[stage]), {"ru", "en"})
                for lang, template in arm[stage].items():
                    with self.subTest(key=key, stage=stage, lang=lang):
                        self.assertEqual(template["system"], "")
                        fields = []
                        for _, name, fmt, conversion in Formatter().parse(template["text"]):
                            if name is not None:
                                self.assertFalse(fmt or conversion)
                                fields.append(name)
                        self.assertTrue(set(fields) <= allowed)
                        self.assertEqual(fields.count("text"), 1)
                        self.assertNotIn("Markdown", template["text"])
            for lang in ("ru", "en"):
                labels = ("Content:", "Profile:") if lang == "en" and key in ("v15", "v16") else (
                    "Содержание:", "Профиль:")
                summary = render(key, lang, source)
                self.assertIn(labels[0], summary)
                self.assertIn(labels[1], summary)
                self.assertIn(source, summary)
                notes = f"{labels[0]} test {{value}} {labels[1]} style"
                self.assertIsNone(summary_length_screening(source, notes)["reason"])
                self.assertEqual(summary_length_screening("a", notes)["reason"], SUMMARY_TOO_LONG)
                message = render(key, lang, source, notes)
                self.assertIn(notes, message)
                self.assertNotIn("{literal-unseen}", message)

    def test_word_and_character_targets(self):
        source = "alpha    beta\none"
        notes = "Содержание: y Профиль: z"
        for key in ("v09", "v10", "v11", "v12"):
            text = render(key, "ru", source, notes)
            self.assertEqual("3 слов" in text, key != "v09")
            self.assertEqual(f"{len(source)} знак" in text, key in ("v09", "v12"))

    def test_glossary_bounds_and_order(self):
        source = " ".join(f"term{k} alpha beta" for k in range(120))
        source = source + " " + source
        terms = _glossary(source, source[:500])
        self.assertTrue(terms)
        self.assertEqual(terms, _glossary(source, source[:500]))
        self.assertLessEqual(len(terms.split(" · ")), 30)
        self.assertLessEqual(len(terms), min(1200, len(source) * 65 // 1000))
        for item in terms.split(" · "):
            word, tag = item.rsplit(" ", 1)
            self.assertLessEqual(len(word.split()), 4)
            self.assertRegex(tag, r"^\[[123](,[123])*\]$")
        self.assertEqual(_glossary(source, "x" * (len(source) // 2)), "")
        self.assertEqual(_glossary("ab ab " + "x " * 200, "ab"), "")
        self.assertEqual(_glossary(source, "unknown"), "")
        notes = "Content: alpha beta Profile: brief"
        message = render("v12", "en", source, notes)
        self.assertIn("Словарь\n", message)
        self.assertIn(notes, message)
        self.assertNotIn("Словарь\n", render("v11", "en", source, notes))

    def test_section_budgets_and_language(self):
        # 600 words, 30 sentences, 3 actual parts, irrespective of the two planned ones.
        source = ("w " * 19 + "end. ") * 30
        notes = "Содержание: A ◇ B ◇ C Профиль: D"
        for key in ("v13", "v14", "v15", "v16"):
            for lang in ("ru", "en"):
                args = values(notes, source, lang)
                form = parameters(key, lang, "article", args, source)
                self.assertEqual(args, values(notes, source, lang))
                scaled = key == "v16" and lang == "ru"
                self.assertEqual(form["words"], 960 if scaled else 600)
                self.assertIn("320 слов и 16 предложений" if scaled else "200 слов и 10 предложений",
                              form["text"])
                self.assertIn("A ◇ B ◇ C" if key in ("v13", "v14") else "A\n\nB\n\nC", form["text"])
        self.assertEqual(render("v15", "en", source, notes), render("v16", "en", source, notes))
        self.assertEqual(render("v13", "ru", source, notes), render("v14", "ru", source, notes))
        for size, n in [(100, 2), (1020, 3), (9000, 16)]:
            summary = render("v15", "en", "w " * size)
            self.assertIn(f"about {n} meaningful parts", summary)
        self.assertIn("Write both blocks in English", render("v15", "en", source))
        self.assertIn("Напиши", render("v15", "en", source, notes))

    def test_reject_bad_routing(self):
        for key, lang, stage in [("v99", "ru", "summary"), ("v10", "uk", "article"),
                                 ("v13", "en", "continuation")]:
            with self.assertRaises(ValueError):
                parameters(key, lang, stage, {}, "x")


if __name__ == "__main__":
    unittest.main()
