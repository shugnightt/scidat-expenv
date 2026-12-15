import itertools
import unittest

import numpy as np

from research_protocol.shift_range import envelope


class Mixture(unittest.TestCase):
    def test_straddling_zero_and_all_above(self):
        h = np.array([4,4,4,4],dtype=float)/10
        g = np.array([[3,8],[5,9],[9,1],[9,6]],dtype=float)/10
        w = np.array([[1,1,1,1],[0,2,0,2],[2,0,0,2]])
        x = envelope(h,g,np.array([0,0,1,1]),w)
        self.assertAlmostEqual(x["uniform"][0],np.log(6/4))
        self.assertEqual(x["length"][0],0)
        self.assertAlmostEqual(x["length"][1],np.log(5.5/4))
        self.assertAlmostEqual(x["length"][2],np.log(4.5/4))

    def test_unbalanced_blocks_match_exhaustive_enumeration(self):
        rng = np.random.default_rng(42)
        lengths = np.array([1,1,2,2,2,3,3,3,3])
        a = rng.uniform(.01,1,size=(len(lengths),5))
        h = np.ones(len(a))
        expected = [np.mean([row[choices[k-1]] for k,row in zip(lengths,a,strict=True)])
                    for choices in itertools.product(range(5),repeat=3)]
        r = envelope(h,a,lengths,np.ones((1,len(a))))
        np.testing.assert_allclose(r["length_range"][0],[min(expected),max(expected)])
        self.assertAlmostEqual(r["length"][0],-np.log(max(expected)))

    def test_refuse_size_drift(self):
        with self.assertRaises(ValueError):
            envelope(np.ones(2),np.ones((2,2)),np.array([0,1]),np.array([[2,0]]))
