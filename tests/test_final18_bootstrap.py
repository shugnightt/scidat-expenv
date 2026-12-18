from unittest import TestCase

import numpy as np

from research_protocol import final18_bootstrap as b


def samples(slug, n=14):
    rows = []
    for lang in ("ru", "en"):
        for i in range(n):
            key = f"{slug}/{lang}/{i}"
            for a, origin in enumerate(b.SIDES):
                rows.append(dict(group=key, lang=lang, origin=origin, source_id=key, norm=key+"/"+origin,
                                 tts=i/(n-1)+a*.15+1.5*(lang=="ru"),
                                 perturbation=.03+i*.001-a*.003,
                                 shuffle=.0 if i==a else (.01+.0003*i)*(1+(lang=="ru"))))
    return rows


class TestGroupedBootstrap(TestCase):
    def test_shared_clusters_and_cross_language(self):
        x, y = samples("x"), samples("y")
        for i in range(7):
            y[2*i]["norm"] = x[2*i+1]["norm"]
            for j in (0, 1):
                y[28+2*i+j]["group"] = y[2*i+j]["group"]
        mult, info = b.counts({"x": x, "y": y}, 120)
        np.testing.assert_array_equal(mult["x"][:, :14], mult["y"][:, 28:42])
        np.testing.assert_array_equal(mult["x"][:, ::2], mult["x"][:, 1::2])
        self.assertEqual(info["overlaps"], [dict(pair=["x", "y"], groups=7, texts=7, conflicts=7)])
        alt, _ = b.counts({"y": y[::-1], "x": x[::-1]}, 120)
        for k in ("x", "y"):
            np.testing.assert_array_equal(alt[k][:, ::-1], mult[k])
            np.testing.assert_array_equal(alt[k][:, :28].sum(axis=1), 28)
        self.assertGreater(mult["x"].max(), 2)

    def test_exact_published_and_resampled_statistics(self):
        x = samples("x")
        grid = b.counts({"x": x}, 9)[0]["x"]
        result = b.replicate(x, grid, check=range(10))
        self.assertEqual(sorted(result), ["all", "en", "ru"])
        self.assertTrue(np.all(result["all"][:, 2] == abs(result["all"][:, 1])))
        self.assertTrue(np.all(result["all"][:, 3] > 0.))
        self.assertFalse(np.allclose(result["all"][:, 3],
                                     (result["en"][:, 3]+result["ru"][:, 3])/2))

    def test_one_sided_family_uses_full_matrix(self):
        array = np.zeros((101, len(b.FIELDS)))
        err = np.linspace(-1., 1., 100)
        noise = array.copy()
        for j in b.LOW:
            noise[1:, j] = err
        vals = dict(scidat=dict(ru=array, en=array), x=dict(ru=2+noise), y=dict(en=.05-noise))
        z = b.contrast(vals)
        self.assertEqual(z["hypotheses"], 6)
        np.testing.assert_allclose(z["critical"], np.quantile(abs(err)/err.std(ddof=1),
                                   .95, method="higher"))
        self.assertTrue(z["comparisons"][0]["robust_win"])
        self.assertFalse(z["comparisons"][1]["robust_win"])
        self.assertTrue(z["comparisons"][1]["point_win"])

    def test_no_hidden_thinning_or_duplicate(self):
        x = samples("x")
        x[0]["norm"] = x[2]["norm"]
        with self.assertRaises(ValueError):
            b.counts({"x": x})
        x = samples("x")
        grid = np.ones((1, len(x)), dtype=int)
        grid[0, 3] = 0
        with self.assertRaises(ValueError):
            b.replicate(x, grid)
