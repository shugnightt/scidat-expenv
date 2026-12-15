import unittest

import numpy as np

from research_protocol.participation import summarize, compare


class ParentCoverage(unittest.TestCase):
    def test_assigned_and_observed(self):
        def row(h,g):
            def item(n):
                return dict(n=n, chars=12000, covered=5500*n)
            return dict(ok=True,official=True,short=False,human=item(h),generated=item(g))
        out=summarize([row(0,0), row(2,0),row(0,1),row(1,2),
                       dict(ok=True,official=False,short=True,reason="shuffle"),
                       dict(ok=False,official=False,short=False,reason="missing")])
        self.assertEqual(out["assigned"],6)
        self.assertEqual(out["completed"],5)
        self.assertEqual(out["short"],1)
        self.assertEqual(out["support"],dict(neither=1,h_only=1,g_only=1,both=1))
        self.assertEqual(out["human"]["longer_without_segment"],2)
        self.assertEqual(out["generated"]["contributing"],2)
        self.assertAlmostEqual(out["generated"]["concentration_equivalent"],1.8)
        self.assertIsNone(summarize([])["generated"]["concentration_equivalent"])

    def test_all_draws_by_parent(self):
        weights = np.array([[1,1,1,1],[1,1,1,1],[1,1,1,1]])
        out = compare([2,0,1,1],[0,2,0,4],weights)
        self.assertEqual((out["both"],out["lost"],out["gained"],out["neither"]),(1,2,1,0))
        self.assertEqual(out["uncertainty_pp"]["q"],[-25.]*3)
        self.assertEqual(out["uncertainty_segments"]["q"],[2.]*3)
        self.assertIsNone(compare([0]*4,[0]*4,weights)["jaccard"])
        with self.assertRaises(ValueError):
            compare([1,0],[1,1],weights)
