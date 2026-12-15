import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from research_protocol.cue_transfer import features, clean_split, auc_samples, logistic, margins


class CueTest(unittest.TestCase):
    def test_fragment_markers(self):
        r = features("Мы в 2020 г. [12] получили 12,5% для D1.", "ru", 23)
        self.assertAlmostEqual(r["first"],1/r["words"])
        self.assertEqual(r["bracket_num"],r["years"])
        self.assertEqual(r["decimal"],r["percent"])
        self.assertEqual(r["mixed"],r["percent"])
        r = features(("Nothing green beyond a simple border. " * 100), "en", 780)
        self.assertAlmostEqual(r["adjacent"],1.0)
        self.assertAlmostEqual(r["distant"],1.0)

    def test_bootstrap(self):
        y = np.array([0,1,1,0,1,0,0,1])
        ids = np.array([0,0,0,1,1,1,2,2])
        scores = np.array([0.3,1,0.2,0.3,0.3,1,0.2,1])
        draws = np.array([[0,2,1],[2,1,0],[1,1,1]])
        for balanced in (True,False):
            estimates = auc_samples(y,scores,ids,draws,balanced)
            for i,counts in enumerate(np.vstack((np.ones(3),draws))):
                w = counts[ids].astype(float)
                if balanced:
                    for j in range(len(w)):
                        w[j] /= np.sum((y==y[j])&(ids==ids[j]))
                self.assertAlmostEqual(estimates[i], roc_auc_score(y,scores,sample_weight=w))

    def test_fit_with_constant(self):
        x = np.array([[1,0],[1,0],[1,2],[1,2]])
        y = np.array([0,0,1,1])
        b = logistic(x,y,np.ones(4))
        s = margins(b,x)
        self.assertTrue(s[0]<0<s[-1])
        self.assertAlmostEqual(b["coef"][1],0)

    def test_group_leak(self):
        a = dict(source_id="a",duplicate_group="a",sha256="h")
        with self.assertRaises(ValueError):
            clean_split([a],[dict(a,source_id="b",sha256="j")])
