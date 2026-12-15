import math
import unittest

import numpy as np
from scipy.spatial.distance import pdist, squareform

from research_protocol.numeric_replay import intervals, ols, prim, require_close, select


class NumericReplay(unittest.TestCase):
    def test_exact_trees_with_duplicates_and_ties(self):
        points = np.array([[0,0],[1,1],[0,1],[1,0],[1,1]],float)
        self.assertAlmostEqual(prim(squareform(pdist(points))),3)
        self.assertAlmostEqual(prim(squareform(pdist([[1.,2.],[10.,14.]]))),15)
        self.assertAlmostEqual(prim(squareform(pdist([[2.],[-5.],[4.],[1.]]))),9)

    def test_ownership(self):
        self.assertEqual(intervals(511),[[0,510,0,255],[1,511,255,511]])
        self.assertEqual(intervals(892),[[0,510,0,446],[382,892,446,892]])
        for n in (1,509,510,511,513,893,1200,1802,4000,32123):
            coords = intervals(n)
            self.assertEqual([x for a,b,s,e in coords for x in range(s,e)],list(range(n)))
            self.assertTrue(all(b-a<=510 and a<=s<e<=b for a,b,s,e in coords))

    def test_scaling_and_guard(self):
        x = [2,3,6,9,27,42]
        self.assertAlmostEqual(ols(x,[3*math.sqrt(v) for v in x]),.5)
        for example in ([1.001],[np.nan],[.4,1.]):
            with self.assertRaises(ValueError):
                require_close(example,[1.],"test",{})

    def test_selection_does_not_use_outcomes(self):
        rows = [dict(lang=l,origin=o,source_id=l+"-"+str(n),token_coverage=dict(n_tokens=n))
                for l in ("ru","en") for o in ("human","generated") for n in (1090,1510,3600,3900,6000,11200,11900)]
        a = select(rows)
        self.assertEqual(len(a),8)
        self.assertEqual(a,select(list(reversed(rows))))
        self.assertEqual({sid for sid,o in a},{"en-1510","en-3900","ru-3600","ru-11200"})
