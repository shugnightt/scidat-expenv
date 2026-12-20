import unittest

import numpy as np

from measurement.statistics import index_shuffle
from research_protocol import language_grid as lg


class LanguageShuffle(unittest.TestCase):
    weights = np.array([[1, 1, 1], [2, 1, 0]])

    def prepare(self, lang, values):
        parents = [dict(lang=lang, source_id=f"{lang}-{k}") for k in range(3)]
        edges = np.linspace(0., 12., 13)
        data = dict(shuffle=values, tts=np.ones_like(values), perturbation=np.ones_like(values))
        return lg.prepare(data, parents, self.weights, edges, np.tile(edges, (2, 1)))

    def reference(self, ru, en, draw):
        rows = [dict(lang=lang, source_id=f"{lang}-{k}", origin=origin,
                     occurrence=copy, shuffle=side[k])
                for lang, block in (("ru", ru), ("en", en))
                for origin, side in zip(lg.ORIGINS, block)
                for k, count in enumerate(draw) for copy in range(count)]
        return index_shuffle(rows)

    def test_raw_endpoint_and_zero_in_one_language(self):
        ru = np.array([[[0., 0., 0.]], [[2., .1, .2]]])
        en = np.array([[[2., .2, .4]], [[0., 0., 0.]]])
        got = lg.combine(self.prepare("ru", ru), self.prepare("en", en), 0, 0)
        expected = [self.reference(ru[:, 0], en[:, 0], w)["value"] for w in self.weights]
        np.testing.assert_allclose(got[:, 2], expected, rtol=0., atol=1e-12)

    def test_zero_raw_mass_only_in_resample(self):
        for side in (0, 1):
            with self.subTest(side=side):
                block = np.full((2, 1, 3), .01)
                block[side, 0, :2] = 0.
                for k, w in enumerate(self.weights):
                    ref = self.reference(block[:, 0], block[:, 0], w)
                    self.assertEqual(ref["reason"], "zero_raw_shuffle_mass" if k else None)
                with self.assertRaisesRegex(ValueError, "zero_raw_shuffle_mass"):
                    lg.combine(self.prepare("ru", block), self.prepare("en", block), 0, 0)

    def test_support_uses_selected_arms(self):
        ru = np.full((2, 2, 3), .01)
        en = ru.copy()
        ru[1, 0] = en[1, 1] = 0.
        r, e = self.prepare("ru", ru), self.prepare("en", en)
        with self.assertRaisesRegex(ValueError, "zero_raw_shuffle_mass"):
            lg.combine(r, e, 0, 1)
        for i, j in ((1, 0), (0, 0), (1, 1)):
            expected = [self.reference(ru[:, i], en[:, j], w)["value"] for w in self.weights]
            np.testing.assert_allclose(lg.combine(r, e, i, j)[:, 2], expected, rtol=0., atol=1e-12)

    def test_invalid_raw_shifts_in_either_class(self):
        for side in (0, 1):
            for value in (-1e-12, 2.00001, np.inf, np.nan):
                with self.subTest(side=side, value=value):
                    block = np.full((2, 1, 3), .01)
                    block[side, 0, 0] = value
                    with self.assertRaisesRegex(ValueError, "Invalid cosine shift"):
                        self.prepare("en", block)
