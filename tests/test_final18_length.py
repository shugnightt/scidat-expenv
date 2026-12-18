from itertools import permutations, product
import math
import unittest

from research_protocol.final18_length import expected, EPS


class ShuffleExpected(unittest.TestCase):
    def test_exact_enumeration_with_zeros_and_two_languages(self):
        blocks = {"ru": ([0, .01, .012], [0, .02, .002]),
                  "en": ([.004, .003], [.005, .006])}
        h = [x+EPS for left, _ in blocks.values() for x in left]
        # Hold H fixed because the relative permutation in a language is uniform.
        vals = []
        for parts in product(*(permutations(right) for _, right in blocks.values())):
            g = [y+EPS for part in parts for y in part]
            vals.append(sum(x/sum(h)*math.log((x/sum(h))/(y/sum(g))) for x,y in zip(h,g)))
        self.assertAlmostEqual(expected(blocks)["mean"], math.fsum(vals)/len(vals), places=11)

    def test_identical_distributions_with_and_without_spread(self):
        self.assertAlmostEqual(expected({"ru":([.01]*3, [.01]*3)})["mean"], 0)
        self.assertGreater(expected({"ru":([0, .01], [0, .01])})["mean"], 5)
        self.assertGreater(expected({"ru":([.005, .01], [.005, .01])})["mean"], 0)

    def test_total_language_mass(self):
        value = expected({"ru":([1], [.25]), "en":([.25], [1])})
        self.assertGreater(value["mean"], 0)
        for t in value["terms"].values():
            self.assertAlmostEqual(t["total"], t["language"])

    def test_invalid_inputs(self):
        for x in ([], [-.1], [float("nan")], [.5, .2]):
            with self.assertRaises(ValueError):
                expected({"en": (x, [1])})
