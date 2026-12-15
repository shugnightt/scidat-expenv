import unittest

import numpy as np
from sklearn.metrics import f1_score

from research_protocol.cutpoints import exact_cut, metrics


class ThresholdTest(unittest.TestCase):
    def test_tied_logits(self):
        y = np.array([0,1,1,0])
        x = np.zeros(4)
        result = exact_cut(y,x)
        self.assertEqual(result["cut"],0)
        self.assertEqual(result["ties"],2)
        self.assertAlmostEqual(result["f1"],1/3)

    def test_nonzero(self):
        result = exact_cut(np.array([1,0,1,0]),np.array([3.,1.,2.,-3.]))
        self.assertEqual(result["cut"],2)
        self.assertEqual(result["f1"],1)

    def test_weighted(self):
        y = np.array([0,0,1,1])
        x = np.array([0.3,-1.,2.,-2.])
        w = np.array([[1,1,1,1],[3,1,2,1]])
        values, counts = metrics(y,x,0.,w)
        self.assertEqual(counts,[1,1,1,1])
        self.assertAlmostEqual(values["fnr"][1],1/3)
        self.assertAlmostEqual(values["fpr"][1],0.75)
        self.assertAlmostEqual(values["macro_f1"][1],
                               f1_score(y,x>=0.,sample_weight=w[1],average="macro"))
