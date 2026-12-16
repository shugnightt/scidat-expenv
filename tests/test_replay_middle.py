import re
import unittest
from collections import Counter

from generation.screening import summary_length_screening
from research_protocol import replay_early, replay_middle as r


def fixture(lang):
    # Repeated synthetic measurement records, not excerpts from a research input.
    if lang == "ru":
        source = " ".join(
            f"Метка {n} связывает фильтр с синим каналом после обработки сигнала [7]. "
            f"Датчик серии {n} передаёт поток после контрольной проверки соседнего узла."
            for n in range(18))
        notes = "Содержание: Метка и фильтр определены. ◇ Датчик измеряет поток. Профиль: Кратко."
    else:
        source = " ".join(
            f"Marker {n} links the filter to the blue channel after processing [7]. "
            f"Sensor series {n} transmits the stream after checking the adjacent node."
            for n in range(18))
        notes = "Content: Marker and filter identified. ◇ Sensor checks stream. Profile: Brief."
    return source, notes


def grams(text):
    tokens = re.findall(r"[^\W_]+", text.casefold().replace("ё", "е"))
    return Counter(tuple(tokens[i:i+5]) for i in range(len(tokens)-4))


def cues(text):
    return [s[2:] for s in text.splitlines() if s.startswith("+ ")]


class ReplayMiddleTests(unittest.TestCase):
    def test_inventory(self):
        labels = [*r.ARMS, *r.ALIASES, *r.COMBOS]
        self.assertCountEqual(labels, [f"v{x}" for x in range(17, 29)])
        self.assertEqual(r.ALIASES, {"v18": "v17"})
        for key, pair in r.COMBOS.items():
            self.assertEqual(pair, ("v19", "v11" if key in ("v23", "v27") else "v10"))
        for key, arm in r.ARMS.items():
            self.assertEqual((arm["first"], arm["writer"], arm["kind"]), ("low", "low", "summary"))
            self.assertIn("Reconstruction", arm["note"])
            if key != "v25":
                self.assertEqual(arm["summary"], r.ARMS["v17"]["summary"])
        self.assertEqual(r.ARMS["v20"]["article"], r.ARMS["v25"]["article"])
        self.assertNotEqual(r.ARMS["v20"]["summary"], r.ARMS["v25"]["summary"])

    def test_bilingual_render(self):
        for lang in ("ru", "en"):
            source, summary = fixture(lang)
            self.assertIsNone(summary_length_screening(source, summary)["reason"])
            for key, arm in r.ARMS.items():
                for stage, notes in (("summary", None), ("article", summary)):
                    with self.subTest(key=key, lang=lang, stage=stage):
                        text = r.transform(key, stage, source, notes, language=lang)
                        params = dict(words=len(source.split()), language=lang, text=text,
                                      source_length=len(source), content_length_target=round(len(source)*.30),
                                      content_label="Содержание", profile_label="Профиль")
                        actual = r.parameters(key, lang, stage, params)
                        wire = arm[stage][lang]["text"].format(**actual)
                        self.assertEqual(wire.count(text), 1)
                        self.assertEqual(params["words"], len(source.split()))
                        if notes is None:
                            self.assertEqual(text, source)
                            self.assertEqual(actual["words"], 2)
                        else:
                            self.assertNotIn("◇", text)
                            self.assertLessEqual(len(text)*2, len(source))
                            self.assertEqual(actual["words"], round(params["words"] * (1.6 if lang == "ru" else 1)))

    def test_inheritance_and_cue_control(self):
        for lang in ("ru", "en"):
            source, summary = fixture(lang)
            inherited = replay_early.parameters("v16", lang, "article", {"text": summary}, source)
            texts = {key: r.transform(key, "article", source, summary, language=lang)
                     for key in ("v17", "v18", "v19", "v20", "v24", "v25")}
            self.assertEqual(r.ARMS["v17"]["article"], replay_early.ARMS["v16"]["article"])
            self.assertEqual(texts["v17"], inherited["text"])
            self.assertEqual(texts["v17"], texts["v18"])
            self.assertTrue(texts["v19"].startswith(texts["v17"] + "\n\n+ "))
            self.assertEqual(texts["v20"], texts["v25"])
            self.assertTrue(cues(texts["v19"]))
            for key in ("v19", "v20", "v24", "v25"):
                with self.subTest(lang=lang, key=key):
                    rendered = texts[key]
                    self.assertCountEqual(cues(rendered), cues(texts["v19"]))
                    self.assertFalse((grams(rendered) - grams(summary)).keys() & grams(source).keys())
                    self.assertLessEqual(len(rendered) + 60, len(source) * 48 // 100)
                    for row in cues(rendered):
                        self.assertLessEqual(len(row.split(", ")), 4)
                        for item in row.split(", "):
                            self.assertIn(item, source)
                            self.assertLessEqual(len(item.split()), 4)
            targets = re.findall(r"≈ (\d+) / (\d+)", texts["v24"])
            self.assertEqual(len(targets), 2)
            self.assertEqual(sum(int(w) for w, _ in targets), inherited["words"])
            self.assertNotIn("≈", texts["v20"])

    def test_excerpt_only(self):
        for lang in ("ru", "en"):
            source, notes = fixture(lang)
            rendered = r.transform("v26", "article", source, notes, language=lang)
            excerpts = rendered.split("\n\n")[1:-1]
            self.assertTrue(excerpts)
            self.assertLessEqual(len("\n\n".join(excerpts)) * 100, len(source) * 33)
            self.assertNotIn(notes.split("◇")[0], rendered)
            for excerpt in excerpts:
                self.assertIn(excerpt, source)
                self.assertLessEqual(len(excerpt.split()), 42)
            self.assertEqual(rendered, r.transform("v26", "article", source, notes, language=lang))

    def test_numeric_spans_and_ambiguous_citations(self):
        for value in ("−1.25 mg", "+3,50 %", "10–20 кг"):
            sentence = f"Marker reached {value} near the filter after processing [3] [5]."
            cue = r._cue(r._Match(0, 0, 1.0, sentence, frozenset(("marker", "filter"))))
            self.assertIn(value, cue)
            self.assertNotIn("[", cue)
            self.assertNotIn("5]", cue)

    def test_failures_are_distinct_from_protocol_errors(self):
        source, notes = fixture("en")
        for key in r.ARMS:
            for bad in ("", "Content: X Profile: Z Profile: P", "Content: " + source + " Profile: Z"):
                with self.assertRaises(r.InvalidBrief):
                    r.transform(key, "article", source, bad, language="en")
        for key in ("v19", "v26"):
            with self.assertRaises(r.InvalidBrief):
                r.transform(key, "article", source, "Content: Gamma Zeta Profile: Filter marker", language="en")
        for key, stage in (("v21", "article"), ("v17", "typo")):
            with self.assertRaises(ValueError) as caught:
                r.transform(key, stage, source, notes, language="en")
            self.assertNotIsInstance(caught.exception, r.InvalidBrief)
