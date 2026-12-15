import unittest

import numpy as np

from research_protocol.resampled_floor import arrays, prepare
from research_protocol.median_floor import bound
from measurement.statistics import index_shuffle


def fixture():
    rows=[dict(lang="ru",origin=side,source_id=str(99-i),shuffle=(i+1+k)/31)
          for k,side in enumerate(("human","generated")) for i in range(12)]
    a=np.random.default_rng(42).multinomial(12,[1/12]*12,size=7)
    a[0]=[0]*11+[12]
    return rows,np.column_stack([a,a])


class PairedResample(unittest.TestCase):
    def test_schedules_with_repeated_and_absent_parents(self):
        rows,w=fixture()
        state=prepare(rows,w)
        for i,counts in enumerate(w):
            p,_,value=arrays(state,i,True)
            explicit=[dict(r,occurrence=j) for r,n in zip(rows,counts) for j in range(n)]
            self.assertAlmostEqual(value,index_shuffle(explicit)["value"],places=12)
            self.assertLessEqual(bound(p)["floor"],value+1e-12)

    def test_different_class_weights_fail(self):
        rows,w=fixture()
        w[0,0]=1
        with self.assertRaises(ValueError):
            prepare(rows,w)
