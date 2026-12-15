import unittest

from research_protocol.cross_order import contrast


def score(value, valid=True):
    return dict(strict=valid, same=value, together=value, gap_g=not value, gap_h=False, gap_unclear=False)


class TestCrossOrder(unittest.TestCase):
    def test_partial_bounds_preserve_known_votes(self):
        left = [{"a":score(True), "b":score(False)}, {"a":score(True), "b":score(True)}]
        right = [{"a":score(False), "b":score(False)}, {"a":score(True), "b":score(False, False)}]
        c = contrast(["a", "b"], left, right, "strict")
        self.assertEqual(c["n"], 1)
        task = c["scores"]["together"]
        self.assertEqual(task["counts"], [[0, 0, 1], [0, 1, 0]])
        self.assertEqual(task["votes_first_minus_second"]["mean_reduction"], 1)
        self.assertEqual(task["bounds_second_minus_first"], [-0.5, -0.25])
        self.assertEqual(c["scores"]["gap_g"]["bounds_second_minus_first"], [0.25, 0.5])

    def test_no_joint_does_not_mean_no_effect(self):
        c = contrast(["a"], [{"a":score(True)}]*2, [{}, {}], "strict")
        self.assertEqual(c["n"], 0)
        self.assertIsNone(c["scores"]["same"]["votes_first_minus_second"])
        self.assertEqual(c["scores"]["same"]["bounds_second_minus_first"], [-1, 0])
