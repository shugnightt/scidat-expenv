import unittest

import numpy as np

from research_protocol.factorial import compare


class FourCellsTest(unittest.TestCase):
    def test_interaction(self):
        points = np.repeat(np.array([[6.],[5.],[4.],[1.]]), 5, axis=1)
        samples = np.stack((points, points[::-1], points, points))
        result = compare(points, samples)
        self.assertEqual(result["writer_mean"]["point"], [2]*5)
        self.assertEqual(result["brief_mean"]["point"], [3]*5)
        self.assertEqual(result["writer_gain_more_on_evidence"]["point"], [2]*5)
        self.assertEqual(result["writer_joint_both"], 3)
        self.assertEqual(result["writer_mean"]["reverse"], 1)

    def test_average_not_conjunction(self):
        points = np.repeat(np.array([[6.],[2.],[1.],[2.]]), 5, axis=1)
        result = compare(points, np.stack((points,points)))
        self.assertEqual(result["writer_mean"]["joint"], 2)
        self.assertEqual(result["writer_joint_both"], 0)

    def test_no_missing_or_tied_wins(self):
        x = np.zeros((4,5))
        self.assertEqual(compare(x, x[None])["writer_joint_both"], 0)
        x[0,2] = np.nan
        with self.assertRaises(ValueError):
            compare(x, x[None])
