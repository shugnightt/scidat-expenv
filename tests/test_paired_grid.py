import unittest

import numpy as np

from measurement.statistics import tts_histogram
from pipeline.analysis import bin_edges
from research_protocol.paired_grid import grouped_bins, grid_scores, paired_shuffle, verify_group


class SharedBins(unittest.TestCase):
    def test_equal_counts_on_shared_edges_with_missing_parents_and_duplicates(self):
        # Both rows from parent a must follow one another into or out of a draw.
        def panel(values):
            return [dict(pair_id=key, origin=label, tts=float(x))
                    for key, label, x in zip("aabbcc", ("human", "generated")*3, values)] + [
                        dict(pair_id="a", origin="generated", tts=1.0)]
        panels = [panel([0, 0, 1, 2, 1, 1]), panel([0, 12, 1, 5, 1, 1])]
        ids = {"a": 0, "b": 1, "c": 2}
        edges = np.arange(13)
        groups = [grouped_bins(rows, ids, edges) for rows in panels]
        w = np.array([[1, 1, 1], [0, 2, 1], [3, 0, 0], [0, 0, 3]])
        grids, scores = grid_scores(groups, w)
        for i, draw in enumerate(w):
            support = [r["tts"] for rows in panels for r in rows if draw[ids[r["pair_id"]]]]
            np.testing.assert_array_equal(grids[i], bin_edges(support, 12))
            for j, rows in enumerate(panels):
                h, g = ([v["tts"] for v in rows if v["origin"] == k
                         for _ in range(draw[ids[v["pair_id"]]])] for k in ("human", "generated"))
                for variant, bins in enumerate((edges, grids[i])):
                    ref = tts_histogram(h, g, edges=bins)["profiles"][0]
                    self.assertAlmostEqual(scores[j][variant][i], abs(ref["forward"]-ref["reverse"]))

    def test_pairing_order_and_zero_mass(self):
        rows = [dict(pair_id=str(i), origin=origin, shuffle=value)
                for origin in ("human", "generated") for i, value in enumerate([0., .1, .2])]
        self.assertAlmostEqual(paired_shuffle(rows[2:] + rows[:2]), 0.)
        rows[4]["shuffle"] = 0.
        self.assertGreater(paired_shuffle(rows), 0.)
        rows[5]["shuffle"] = 0.
        self.assertIsNone(paired_shuffle(rows))

    def test_segment_permutation_allowed_but_missing_or_changed_human_rejected(self):
        parents = [dict(source_id="a", lang="en", quintile=1)]
        rows = [dict(pair_id="a", ordinal=1, lang="en", quintile=1, measurement_signature="same",
                     tts=8., perturbation=.01, shuffle=.01, text_sha256=o, origin=o)
                for o in ("human", "generated")]
        alternative = [dict(rows[0], tts=8.5), rows[1]]
        verify_group([rows, alternative], parents, "segments", "same")
        for bad in ([rows[1]], [dict(rows[0], text_sha256="X"), rows[1]],
                    [dict(rows[0], tts=None), rows[1]]):
            with self.assertRaises(ValueError):
                verify_group([rows, bad], parents, "segments", "same")
