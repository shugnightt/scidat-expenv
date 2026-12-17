import unittest

from research_protocol.replay_continue import classify


class CoverageTest(unittest.TestCase):
    def setUp(self):
        self.ids = {i: "ru" if i < 40 else "en" for i in range(80)}
        self.rows = [dict(source_id=i, pair_id=i, origin=o, lang=lang, official=True,
                          status="ok", reason=None, perturbation=0.1)
                     for i, lang in self.ids.items() for o in ("human", "generated")]

    def test_complete(self):
        self.assertEqual(classify(self.rows, self.ids, [80, 80]), "complete")
        for bad in (self.rows[:-1], self.rows[:-1] + self.rows[:1]):
            with self.assertRaises(ValueError):
                classify(bad, self.ids, [80, 80])

    def test_undefined_and_balance(self):
        for r in self.rows:
            if r["source_id"] in (0, 1, 40, 41):
                r["official"] = False
                if r["lang"] == "en" and r["origin"] == "generated":
                    r.update(status="invalid", reason="perturbation:no_eligible_dictionary_positions",
                             perturbation=None)
        self.assertEqual(classify(self.rows, self.ids, [76, 76]), "partial_coverage")
        for row, edit in [(80, dict(official=True)), (81, dict(reason="system error")),
                          (1, dict(status="invalid")), (2, dict(lang="en"))]:
            with self.assertRaises(ValueError):
                classify([dict(r, **edit) if j == row else r for j, r in enumerate(self.rows)],
                         self.ids, [76, 76])
        with self.assertRaises(ValueError):
            classify(self.rows, self.ids, [80, 80])

    def test_unexplained_omission(self):
        for i in (0, 1, 80, 81):
            self.rows[i]["official"] = False
        with self.assertRaises(ValueError):
            classify(self.rows, self.ids, [78, 78])
