from itertools import combinations
import unittest

import numpy as np

from research_protocol.median_floor import arrange, bound


class Floor(unittest.TestCase):
    def test_exhaustive_half_subset_optima(self):
        # The exact best lower-half mean over q is obtained at q equal to each subset mean.
        rng=np.random.default_rng(42)
        for size in (2,4,8,10):
            for n in (3,6,9):
                for shape in (.05,.5,2.,100.):
                    v=rng.dirichlet(np.full(n,shape))+1e-10
                    v/=v.sum()
                    p=np.stack([rng.permutation(v) for _ in range(size)])
                    result=bound(p)
                    exact=[]
                    for group in combinations(range(size),size//2):
                        sub=p[list(group)]
                        mean=sub.mean(axis=0)
                        exact.append(np.sum(sub*np.log(sub/mean),axis=1).mean())
                    for key in ("jensen","centered","quadratic","floor"):
                        self.assertLessEqual(result[key],min(exact)+1e-12)
                    self.assertLessEqual(min(exact),result["uniform"]+1e-12)

    def test_replay_of_actual_128_schedule(self):
        rng=np.random.default_rng(991)
        rows=[dict(lang="en",source_id=str(i//2),occurrence=i%2,origin=side,shuffle=float(rng.random()))
              for i in range(32) for side in ("human","generated")]
        p,q,actual=arrange(rows)
        f=bound(p)
        self.assertGreater(f["floor"],0)
        self.assertLessEqual(f["floor"],actual)
        for r in rows:
            if r["origin"]=="generated":
                r["shuffle"]=.01
        p2,q2,flat=arrange(rows[::-1])
        np.testing.assert_array_equal(p,p2)
        self.assertAlmostEqual(flat,f["uniform"],places=12)

    def test_flat_human_vector(self):
        self.assertEqual(bound(np.ones((128,7))/7)["floor"],0)

    def test_same_order_cannot_certify_positive_floor(self):
        self.assertEqual(bound(np.tile([.1,.2,.7],(128,1)))["floor"],0)

    def test_not_permutations(self):
        with self.assertRaises(ValueError):
            bound(np.array([[.25,.75],[.50,.50]]))
