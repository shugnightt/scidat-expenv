import unittest

import numpy as np

from research_protocol.typography_effect import changes, independent_pool, normalize


class TypographyTest(unittest.TestCase):
    def test_allowed_substitutions(self):
        item = "«A—B»\u00a0= 7–8 × −2; 'x' [12]."
        self.assertEqual(normalize(item,"combined"),'"A-B" = 7-8 × −2; \'x\' [12].')
        self.assertEqual(normalize(item,"dash"),item.replace("–","-").replace("—","-"))
        self.assertEqual(normalize(normalize(item,"combined"),"combined"),normalize(item,"combined"))

    def test_pooling_last_short(self):
        a,b = independent_pool(np.array([2.,-3.,0.25,8.]),[0,0,1,2],[510,1,8,510],[511,8,510])
        np.testing.assert_array_equal(a,[2.,0.25,8.])
        np.testing.assert_allclose(b,[(1020-3)/511,0.25,8.])
        with self.assertRaises(ValueError):
            independent_pool(np.array([2.,3.]),[0,1],[510,1],[511])

    def test_unchanged_included(self):
        y = np.array([0,1,0,1])
        w = np.array([[1,1,1,1],[2,2,0,0]])
        a = np.array([-1.,1.,-1.,1.])
        b = a.copy()
        b[0] = 0.1
        detail = changes(y,w,a,b)
        np.testing.assert_allclose(detail["flips"], [0.25,0.5])
        np.testing.assert_allclose(detail["fpr"],[0.5,1.0])
        np.testing.assert_allclose(detail["auroc"],[0,0])
        np.testing.assert_allclose(detail["h_shift"],[0.55,1.1])
