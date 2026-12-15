"""Checks for balanced transfer contrasts and the use of errors at the locked cutoff."""
import unittest
from unittest.mock import patch

import numpy as np

from research_protocol.expanded_outcomes import effects, rates
from research_protocol.expanded_transfer import ARMS, CHECKS, EXTRA, INTERNAL, expected, training_plan


class MixtureEffects(unittest.TestCase):
    def test_rates_by_class_and_threshold_ties(self):
        y = np.array([0, 1, 0, 1])
        logits = np.array([0, 0, -1, -2])
        weights = np.array([[1, 1, 1, 1], [1, 2, 2, 1], [0, 2, 2, 0]])
        out = rates(y, logits, weights)
        for key in ("fpr", "fnr"):
            np.testing.assert_array_equal(out[key], [0.5, 1/3, 0])

    def test_empty_class_is_an_error(self):
        with self.assertRaises(ValueError):
            rates(np.array([1, 1]), np.ones(2), np.ones((1, 2)))

    def test_changes_pair_the_same_draw_and_seed(self):
        rows = {(name, s): {"auroc": np.array([i*s, i-s, -i])}
                for s in (2, 5) for i, name in enumerate(ARMS)}
        m = effects(rows, [5, 2], "auroc")
        np.testing.assert_array_equal(m["mixed-brief"], [[5, 1, -1], [2, 1, -1]])
        np.testing.assert_array_equal(m["mixed-outline"], m["mixed-brief"] + m["brief-outline"])

    def test_all_internal_and_external_receipts(self):
        self.assertEqual(len(INTERNAL), 3)
        self.assertEqual(len(CHECKS) + len(EXTRA), 1+3+13)
        self.assertFalse(set(CHECKS).intersection(EXTRA))
        self.assertEqual(set(expected(False)) & set(expected(True)), set())

    @patch("research_protocol.expanded_transfer.tokenize")
    def test_duplicated_source_in_holdout(self, encode):
        rows = {k: {"train":[dict(group="a")], "validation":[dict(group="b")],
                    "internal_test":[dict(group="a" if k=="brief" else "c")]} for k in ARMS}
        with self.assertRaisesRegex(ValueError, "Parent leakage"):
            training_plan(None, "mixed", 7, rows, dict(seeds=[7]), None, None)
        encode.assert_not_called()
