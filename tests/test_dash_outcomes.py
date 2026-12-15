import unittest

import numpy as np

from research_protocol.dash_outcomes import check_point, compare, details


class DashOutcomeTest(unittest.TestCase):
    def test_ties_and_errors(self):
        y = np.array([0,0,1,1])
        w = np.array([[1,1,1,1],[0,2,1,1],[1,1,2,0]])
        data = check_point(y,np.array([-1.,0.,0.,1.]),w)
        np.testing.assert_allclose(data["auroc"],[.875,.75,.75])
        np.testing.assert_allclose(data["fpr"],[.5,1,.5])
        np.testing.assert_allclose(data["fnr"],[0,0,0])
        self.assertAlmostEqual(data["macro_f1"][0],1/3+2/5)

    def test_same_draws_and_init(self):
        def seed(x):
            return {k:dict(auroc=np.array(v)+x) for k,v in
                    {"00":[.4,.2,.3],"01":[.35,.2,.25],"10":[.55,.3,.4],"11":[.55,.3,.4]}.items()}
        data = compare([seed(0),seed(.02)],True)
        np.testing.assert_allclose(data["11-00"]["auroc"]["seeds"],[.15,.15])
        np.testing.assert_allclose(data["11-00"]["auroc"]["bonferroni_8"],[.1,.1])
        self.assertNotIn("bonferroni_8",data["11-01"]["auroc"])
        self.assertAlmostEqual(data["interaction"]["auroc"]["mean"]["point"],.05)

    def test_both_initializations(self):
        with self.assertRaises(ValueError):
            details(np.ones((1,9)))
        with self.assertRaises(ValueError):
            details(np.full((2,9),np.nan))
