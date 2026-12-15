import math
import unittest

import numpy as np

from research_protocol.shift_mix import statistics, summary


def make_rows(h, g):
    return [dict(pair_id=p, lang=p[:2], origin=origin, perturbation=value)
            for origin, side in (("human", h), ("generated", g))
            for p, values in side.items() for value in values]


def run(arms, draws=None):
    ids = sorted({r["pair_id"] for rows in arms for r in rows})
    return statistics(arms, [dict(source_id=i) for i in ids],
                      np.array(draws if draws is not None else [[1]*len(ids)]))


class TestShiftMix(unittest.TestCase):
    def test_only_composition(self):
        rows = make_rows({"ru1":[.01]*9, "en1":[.08]}, {"ru1":[.01], "en1":[.08]*9})
        scores, coverage = run([rows])
        s = scores[0]
        self.assertEqual(coverage[0]["human_ru"]["rows"],9)
        for key in ("original","composition","language"):
            self.assertAlmostEqual(s[key][0],math.log(17/73))
        for key in ("within","equal_language","equal_parent","matched_parent","multiplicity","support"):
            self.assertAlmostEqual(s[key][0],0)

    def test_parent_support_shared_across_methods(self):
        h = {"ru1":[.01], "ru2":[.03]*2, "en1":[.08]}
        first = {"ru1":[.02], "ru2":[.04], "en1":[.08]}
        second = {"ru1":[.02], "en1":[.08]}
        data, cov = run([make_rows(h,first),make_rows(h,second)], [[1,2,0],[1,0,2]])
        self.assertEqual(cov[0]["human_ru"]["common"],1)
        self.assertEqual(cov[1]["generated_ru"]["parents"],1)
        for s in data:
            self.assertAlmostEqual(s["matched_parent"][0],math.log(.09/.10))
            self.assertEqual(summary(s)["matched_parent"]["draws"]["n"],1)
            self.assertEqual(summary(s)["matched_parent"]["draws"]["total"],2)
        self.assertAlmostEqual(data[0]["equal_parent"][0], math.log(.10/.11))
        self.assertAlmostEqual(data[1]["equal_parent"][0],0)
        self.assertAlmostEqual(data[1]["equal_language"][0],math.log((.07/3+.08)/.10))

    def test_whole_zero_in_one_language(self):
        a,b = {"ru1":[0.], "en1":[.08]}, {"ru1":[.01], "en1":[.09]}
        s = run([make_rows(a,b)])[0][0]
        for key in ("original","equal_language","equal_parent","matched_parent","within"):
            self.assertAlmostEqual(s[key][0], math.log(.8))
        for key in ("language","multiplicity","composition","support"):
            self.assertAlmostEqual(s[key][0],0)

    def test_swap_sides_reverses_sign(self):
        h,g = {"ru1":[.01]*3, "en1":[.08]}, {"ru1":[.02], "en1":[.09]*2}
        a,b = run([make_rows(h,g), make_rows(g,h)])[0]
        for k in a:
            np.testing.assert_allclose(a[k],-b[k],atol=1e-12)
