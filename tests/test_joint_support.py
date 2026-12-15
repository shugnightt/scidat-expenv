import unittest

import numpy as np
from research_protocol.joint_support import FIELDS, common_kl, evaluate, selection_weights, support


class JointSupportTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(origin=o, source_id=str(j), tts=1+j, perturbation=0.01, shuffle=0.1)
                     for o in ("human","generated") for j in range(7)]

    def test_intersection_before_sample(self):
        self.rows[0]["shuffle"] = None
        self.rows[1]["tts"] = None
        self.rows[-1]["perturbation"] = None
        counts, rows = support(self.rows)
        self.assertEqual(counts, [5, 6])
        seeds, weights = selection_weights(rows, "panel", 4, 20)
        self.assertEqual(len(set(seeds.values())), 2)
        self.assertTrue(np.all(weights.sum(axis=1)==8))
        self.assertTrue(np.all(weights[:,:5].sum(axis=1)==4))
        self.assertTrue(np.isin(weights, [0,1]).all())
        _, rev = support(self.rows[::-1])
        np.testing.assert_array_equal(weights,selection_weights(rev, "panel", 4, 20)[1])
        with self.assertRaises(ValueError):
            selection_weights(rows, "panel", 6, 20)

    def test_common_grid_and_strict_win(self):
        counts = np.ones((5,len(self.rows)), dtype=int)
        np.testing.assert_allclose(common_kl(self.rows, counts, np.linspace(0,8,13)), 0)
        ref = {k:np.array([2.,1.,3.,5.]) for k in FIELDS}
        own = {k:np.ones(4) for k in FIELDS}
        ref["abs_delta"][2] = .5
        fixed = {k:1. for k in FIELDS}
        values, votes = evaluate(ref,own,fixed,np.ones(4),np.ones(4),1.)
        self.assertEqual(values["native_conditional"]["joint"], 2)
        self.assertEqual(values["common_vary_both"]["joint"], 0)
        self.assertEqual(votes["native_vary_both"].tolist(), [True,False,False,True])
