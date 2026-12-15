import unittest

import numpy as np

from research_protocol.cue_change import fit, error, summary


class ResponseChange(unittest.TestCase):
    def test_scale_and_reversal(self):
        x = np.array([[1.,2.,0.],[3.,-4.,0.],[1.,0.,0.],[0.,0.,0.]])
        y = x[:,:2] @ np.array([[2,-2],[1,1.]])
        both = fit(x,y,[True]*3)
        np.testing.assert_allclose(fit(-x,-y,[True]*3),both)
        self.assertTrue(np.all(both[2] == 0))
        units = np.array([3,5,1.])
        np.testing.assert_allclose((x*units)@fit(x*units,y,[True]*3),x@both)
        smaller = fit(x,y,[True,False,True])
        self.assertTrue(np.all(smaller[1:] == 0))
        np.testing.assert_allclose(smaller[0],x[:,0]@y/(x[:,0]@x[:,0]*1.1))

    def test_contrast_centring(self):
        counts = np.array([[2,1,1],[1,0,3]])
        a = np.array([[3.,5],[1,7],[0,2]])
        for i,w in enumerate(counts):
            sample = np.repeat(a,w,axis=0)
            np.testing.assert_allclose(error(counts,a,True)[i],np.var(sample,axis=0))
            np.testing.assert_allclose(error(counts,a,False)[i],np.mean(sample**2,axis=0))
        result = summary(a,dict(all=a+2,feature=np.zeros_like(a)),counts)
        self.assertAlmostEqual(result["scores"]["centred"]["feature"]["point"],1)
        self.assertLess(result["scores"]["raw"]["all"]["point"],1)

    def test_counterproductive_feature(self):
        y = np.array([[-1.],[0.],[1.]])
        report = summary(y,dict(all=-y,feature=y),np.ones((10,3)))
        for key in ("raw","centred"):
            self.assertAlmostEqual(report["scores"][key]["all"]["point"],-3)
            self.assertAlmostEqual(report["scores"][key]["feature"]["point"],-4)
