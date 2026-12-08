import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from pipeline.io import filehash
from research_reproduction import lexicons, shifts


class ShiftsTest(unittest.TestCase):
    def test_independent_bernoulli_trials_preserve_unicode_spans(self):
        text = "  Cat! CAT? Cat\nCat... cat."
        changed, trace = shifts.perturb(text, "en", 0.7, random.Random(11), lambda _: ("lynx",))
        rng = random.Random(11)
        expected = [i for i in range(trace["tokens"]) if rng.random() < 0.7]
        self.assertEqual(trace["selected_token_indexes"], expected)
        self.assertNotEqual(len(expected), round(0.7 * trace["tokens"]))
        self.assertEqual(changed.lower().replace("lynx", "cat"), text.lower())
        self.assertTrue(all(text[a:b].isalpha() for a, b, _ in trace["substitutions"]))

    def test_paper_equations_and_positional_order(self):
        rows = [{"label": l, "perturb_shift": p, "shuffle_shift": s} for l, p, s in
                [("human", 0.25, 0), ("machine", 0.5, 1), ("human", 0.75, 1), ("machine", 1.5, 0)]]
        result = shifts.aggregate_shifts(rows, 0.25)
        self.assertAlmostEqual(result["delta_shift"], -math.log(2))
        self.assertAlmostEqual(result["delta_shift_abs"], math.log(2))
        self.assertAlmostEqual(result["kl_shuffle"], 2 * math.log(5) / 3)
        self.assertEqual(shifts.aggregate_shifts([rows[i] for i in (0, 3, 2, 1)], 0.25)["kl_shuffle"], 0)

    def test_unavailable_values_do_not_remove_positions_or_other_metrics(self):
        rows = [{"label": "human", "perturb_shift": None, "shuffle_shift": 0.4},
                {"label": "machine", "perturb_shift": 0.2, "shuffle_shift": 0.8}]
        result = shifts.aggregate_shifts(rows)
        self.assertIsNone(result["delta_shift"])
        self.assertEqual(result["delta_shift_reason"], "incomplete_document_coverage")
        self.assertEqual(result["kl_shuffle"], 0)
        unequal = shifts.aggregate_shifts(rows + [rows[1]])
        self.assertEqual(unequal["kl_shuffle_reason"], "unequal_class_lengths")
        self.assertEqual(shifts.aggregate_shifts([])["kl_shuffle_reason"], "missing_class")
        for bad in (math.inf, math.nan, -0.1, 2.01):
            with self.assertRaises(ValueError):
                shifts.aggregate_shifts([rows[1], {**rows[0], "shuffle_shift": bad}])
        with self.assertRaises(ValueError):
            shifts.aggregate_shifts(rows, 0)

    def test_zero_cases_follow_the_stated_smoothing(self):
        rows = [{"label": l, "perturb_shift": 0., "shuffle_shift": 0.} for l in ("machine", "human")]
        result = shifts.aggregate_shifts(rows)
        self.assertIsNone(result["delta_shift"])
        self.assertEqual(result["delta_shift_limit"], "undefined")
        self.assertEqual(result["kl_shuffle"], 0.)
        self.assertEqual(result["kl_shuffle_zero_mass_classes"], ["human", "machine"])
        rows[0]["perturb_shift"] = 1.
        self.assertEqual(shifts.aggregate_shifts(rows)["delta_shift_limit"], "negative_infinity")

    def test_selected_metric_has_its_own_stable_random_stream(self):
        text = " ".join(["The lazy brown fox jumped across the clear stream."] * 4)
        with shifts.ShiftEngine(synthetic=True) as engine:
            both = engine.measure(text, "en", 17, shifts.METRICS)
            with patch.object(engine, "_sentences", side_effect=AssertionError):
                delta = engine.measure(text, "en", 17, ["delta_shift"])
            with patch.object(engine, "_dictionary", side_effect=AssertionError):
                shuffle = engine.measure(text, "en", 17, ["kl_shuffle"])
        self.assertEqual(both["perturb_shift"], delta["perturb_shift"])
        self.assertEqual(both["perturbation"], delta["perturbation"])
        self.assertEqual(both["shuffling"], shuffle["shuffling"])
        self.assertEqual(both["shuffle_shift"], shuffle["shuffle_shift"])
        self.assertNotIn("shuffle_shift", delta)
        self.assertNotIn("perturb_shift", shuffle)
        trace = both["shuffling"]
        slots = trace["selected_slots"]
        self.assertEqual([trace["sentence_order"][i] for i in slots], slots[::-1])

    def test_identity_operations_and_unsupported_wordnets(self):
        with shifts.ShiftEngine({"synonym_probability": 0}, synthetic=True) as engine:
            one = engine.measure("Hello.", "en", 42, shifts.METRICS)
            self.assertEqual(one["perturb_shift"], 0.)
            self.assertEqual(one["shuffle_shift"], 0.)
            with patch.object(engine, "_dictionary", return_value=(None, {"reason": "unknown_lexicon"})):
                missing = engine.measure("Hello.", "de", 42, shifts.METRICS)
            self.assertIsNone(missing["perturb_shift"])
            self.assertEqual(missing["perturb_reason"], "unknown_lexicon")
            self.assertEqual(missing["shuffle_shift"], 0.)

    def test_wordnet_tables_and_supplemental_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "wordnets.zip"
            source = "01234-n\tspa:lemma\tperro\n01234-n\tspa:lemma\tcan\n01234-n\teng:lemma\tdog\n"
            with ZipFile(archive, "w") as out:
                out.writestr("omw-1.4/mcr/wn-data-spa.tab", source)
            lookup, identity = lexicons.open_lexicon("es", {}, archive)
            self.assertEqual(lookup("PERRO"), ("can",))
            self.assertEqual(lookup("dog"), ())
            self.assertIn("spa", identity["member"])
            self.assertIsNone(lexicons.open_lexicon("de", {})[0])
            path = Path(tmp) / "de.tab"
            path.write_text("123-n\tdeu:lemma\tHund\n123-n\tdeu:lemma\tKöter", encoding="utf-8")
            spec = {"file": str(path), "sha256": filehash(path), "source": "fixture",
                    "iso3": "deu", "revision": "test1"}
            self.assertEqual(lexicons.open_lexicon("de", {"de": spec})[0]("Hund"), ("Köter",))
            path.write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                lexicons.open_lexicon("de", {"de": spec})

    def test_japanese_tokenizer_offsets_preserve_repeated_words_and_whitespace(self):
        with patch.object(shifts, "japanese_tokenizer") as factory:
            factory.return_value.tokenize.return_value = ["猫", "と", "猫", "。"]
            self.assertEqual(shifts.lexical_spans(" 猫と 猫。\n", "ja"), [(1, 2), (2, 3), (4, 5), (5, 6)])
            factory.return_value.tokenize.return_value = ["猫", "猫"]
            with self.assertRaisesRegex(ValueError, "changed"):
                shifts.lexical_spans("猫と猫", "ja")


if __name__ == "__main__":
    unittest.main()
