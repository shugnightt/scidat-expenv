import unittest

import numpy as np

from research_protocol.fixed_effects import compare


def points(values):
    rows = np.repeat(np.array(values,dtype=float)[:,None],5,axis=1)
    rows[:,4] *= -1
    return rows


class ConditionalEffectsTest(unittest.TestCase):
    def test_control_dependence_and_sign(self):
        p = points([8,6,5,1,6])
        q = compare(p,np.stack([p,p,p[::-1]]))
        self.assertEqual(q["original"]["remove_hint"]["point"],[3]*4+[-3])
        self.assertEqual(q["original"]["link_objects"]["point"],[4]*4+[-4])
        self.assertEqual(q["original"]["interaction"]["point"],[2]*4+[-2])
        self.assertEqual(q["repeat_control"]["interaction"]["point"],[4]*4+[-4])
        self.assertEqual(q["repeat"]["point"],[2]*4+[-2])
        self.assertFalse(q["both_controls"]["absent"]["point"])
        self.assertTrue(q["both_controls"]["linked"]["point"])
        self.assertEqual(q["both_controls"]["both"]["joint"],2)

    def test_synchronized_draws_required(self):
        x,y = points([5,2,3,4,1]),points([1,2,3,4,5])
        q = compare(x,np.stack([x,y]))
        self.assertEqual(q["original"]["absent"]["joint"],1)
        self.assertEqual(q["repeat_control"]["absent"]["joint"],1)
        self.assertEqual(q["both_controls"]["absent"]["joint"],0)

    def test_ties_invalid_and_missing(self):
        z = np.zeros((5,5))
        self.assertEqual(compare(z,z[None])["both_controls"]["both"]["joint"],0)
        for v in (-0.1,np.nan):
            t = z.copy()
            t[3,2] = v
            with self.assertRaises(ValueError):
                compare(z,t[None])
        z[2,-1] = -1
        with self.assertRaises(ValueError):
            compare(z,z[None])
