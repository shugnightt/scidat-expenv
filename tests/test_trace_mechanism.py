from itertools import permutations
import unittest

import numpy as np

from research_protocol.trace_mechanism import allocation, order_terms, EPS


class IndexComponents(unittest.TestCase):
    def test_explicit_every_order_including_duplicates(self):
        x = np.asarray([[.2,.3,.05],[.4,0,.2],[.2,.7,.32],[.6,.01,.9]])
        c = np.array([[1,1,1,1],[0,2,1,1]])
        out = order_terms(x,c)
        for k,r in enumerate(c):
            z = np.repeat(x+EPS,r,axis=0)
            p,d,u = (z/z.sum(0)).T
            for j,q in enumerate([d,u]):
                z = [sum(p*np.log(p/a)) for a in permutations(q)]
                self.assertAlmostEqual(np.mean(z),out["expected"][k,j],12)
                self.assertAlmostEqual(z[0],out["paired"][k,j],12)

    def test_change_h_and_correlation(self):
        a = np.array([[.1,.1,.4],[.4,.4,.1]])
        one = np.ones((1,2))
        left = order_terms(a,one)
        a[:,0] = [.4,.1]
        right = order_terms(a,one)
        self.assertAlmostEqual(left["gain"][0],0,13)
        self.assertAlmostEqual(right["gain"][0],0,13)
        self.assertGreater(right["paired"][0,0],left["paired"][0,0])

    def test_log_mass_exact_cancellation(self):
        a = np.array([[.1,.3,.1],[.2,.1,.3]])
        d,s = allocation(a,np.array([[1,1],[2,0]]))
        self.assertAlmostEqual(d[0,0],d[0,1])
        self.assertAlmostEqual(s[0,0],-.5)
        self.assertAlmostEqual(s[1].sum(),np.log(1/3))

    def test_no_pseudomass_when_all_raw_zero(self):
        with self.assertRaises(ValueError):
            order_terms(np.array([[.1,0,.2],[.2,0,.1]]),np.ones((1,2)))
