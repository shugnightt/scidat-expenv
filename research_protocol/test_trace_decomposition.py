"""Tiny algebra checks only. These fixtures never enter a scientific comparison."""
import unittest

import numpy as np

from .trace_decomposition import ranking


class PairCounting(unittest.TestCase):
    def test_weighted_ties(self):
        y = np.array([1, 0, 0, 1, 0])
        score = np.array([.3, .1, .3, -.1, -.2])
        w = np.array([[1, 1, 1, 1, 1], [1, 2, 0, 0, 3], [0, 0, 1, 4, 1]], dtype=np.int16)
        table = ranking(y, score, w)
        for weights, (wins, total) in zip(w, table):
            cmp = [(weights[i]*weights[j], int(score[i]>score[j]) + .5*int(score[i]==score[j]))
                   for i in np.flatnonzero(y) for j in np.flatnonzero(1-y)]
            self.assertEqual(wins, sum(a*b for a, b in cmp))
            self.assertEqual(total, sum(a for a, b in cmp))

    def test_roc_has_no_partial_ties(self):
        y = np.repeat([0, 1], 500)
        w = np.ones((1, 1000), dtype=np.int16)
        # 6 negatives tied with positives exceed the five-error cap.
        s = np.r_[np.ones(6), np.zeros(494), np.ones(500)]
        self.assertEqual(ranking(y, s, w, True)[0, 2:].tolist(), [0., 1., 1.])
        s[0] = 0.
        self.assertEqual(ranking(y, s, w, True)[0, 2:].tolist(), [1., 1., 1.])
