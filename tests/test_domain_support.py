from itertools import combinations, permutations
from random import Random
import unittest

import numpy as np

from research_protocol.domain_support import LIMITS, length_support, paired_tokens, reachable, selections


def exhaustive(ours, theirs, paired, ratio):
    a, b = ratio
    h, g = ours
    x, y = theirs

    def close(l, r):
        return max(l, r)*b <= a*min(l, r)

    for size in range(min(len(x), len(y), len(h)), 0, -1):
        for ids in combinations(range(len(h)), size):
            for one in permutations(range(len(x)), size):
                if not all(close(h[i], x[j]) for i, j in zip(ids, one)):
                    continue
                choices = [one] if paired else permutations(range(len(y)), size)
                if any(all(close(g[i], y[j]) for i, j in zip(ids, seq)) for seq in choices):
                    return size
    return 0


def example():
    return [dict(origin=o, group=i, source_id=str(i)+o, tokens=(i+1)*100)
            for o in ("human", "generated") for i in range(6)]


class DomainSupport(unittest.TestCase):
    def test_compare_to_exhaustive(self):
        rng = Random(260)
        for paired in (False, True):
            for _ in range(30):
                def lengths(n):
                    return [rng.randrange(2, 20) for _ in range(n)]
                ours = lengths(4), lengths(4)
                theirs = lengths(3), lengths(3 if paired else 4)
                for ratio in LIMITS:
                    self.assertEqual(reachable(ours, theirs, paired, ratio),
                                     exhaustive(ours, theirs, paired, ratio))

    def test_distinct_ends(self):
        self.assertEqual(reachable(([100, 800], [800, 100]), ([100], [100]), False, (2,1)), 0)
        ours = ([100, 500], [500, 100])
        theirs = ([125, 500], [125, 500])
        self.assertEqual(reachable(ours, theirs, True, (5,4)), 0)
        self.assertEqual(reachable(ours, theirs, False, (5,4)), 2)
        self.assertEqual(reachable(([125], [100]), ([99], [125]), True, (5,4)), 0)

    def test_interleaved(self):
        rows = example()
        rows[6:] = rows[:5:-1]
        own = [dict(r, pair_id=r["group"]) for r in rows]
        self.assertEqual(length_support(own, rows, True), [6, 6, 6])
        with self.assertRaises(ValueError):
            paired_tokens(own[1:], "pair_id")

    def test_paired_and_independent(self):
        rows = example()
        rows[6:] = rows[:5:-1]
        for replace in (True, False):
            a, w = selections(rows, 5, True, "F", replace, 100)
            self.assertTrue(np.array_equal(w[:, :6], w[:, :5:-1]))
            self.assertEqual(a["human"], a["generated"])
            b, v = selections(rows, 5, False, "R", replace, 100)
            self.assertFalse(np.array_equal(v[:, :6], v[:, :5:-1]))
            self.assertNotEqual(b["human"], b["generated"])
            self.assertTrue(np.all(v.sum(axis=1) == 10))
            self.assertEqual(v.max() > 1, replace)
            self.assertTrue(np.array_equal(v, selections(rows, 5, False, "R", replace, 100)[1]))

    def test_unequal_unpaired(self):
        rows = example()[1:]
        self.assertEqual(selections(rows, 5, False, "R", False, 8)[1].sum(), 80)
        with self.assertRaises(ValueError):
            selections(rows, 5, True, "F", True, 8)
        with self.assertRaises(ValueError):
            selections(rows, 6, False, "R", True, 8)
