import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .encoders import Synthetic, blocks, encode
from .engine import configuration, measure, shifts
from .geometry import Distances, cosine_shift, mle, windows


class GeometryTests(unittest.TestCase):
    def test_exact_overlapping_context_and_tail(self):
        for n in (0, 1, 510, 511, 2048, 2051, 14000):
            spans = blocks(n, 510, 64)
            self.assertEqual([t for a,b,s,e in spans for t in range(s,e)], list(range(n)))
            self.assertTrue(all(a <= s < e <= b and b-a <= 510 for a,b,s,e in spans))
        grid = windows(2051, 100, 32)
        self.assertEqual(set(range(2051)), {t for a,b in grid for t in range(a,b)})
        self.assertEqual(grid[-1], (1951,2051))

    def test_exact_mst_and_k_neighbours(self):
        coords = np.array([0., 1., 3., 7., 11., 20.])[:,None]
        cfg = configuration({"mle_k": [3]})
        dense = Distances(coords, cfg)
        block = Distances(coords, {**cfg, "distance_tile": 2, "distance_dense_mib": 0})
        for data in (dense, block):
            self.assertEqual(data.mst_energy(np.arange(6), 1),20)
            np.testing.assert_array_equal(data.nearest(3)[0], [1., 3., 7.])
            d = np.linalg.norm(coords[:,None,:] - coords[None,:,:], axis=2)
            np.fill_diagonal(d, np.inf)
            n = np.sort(d,axis=1)[:,:3]
            expected = np.mean(2/np.sum(np.log(n[:,2:3]/n[:,:2]),axis=1))
            self.assertAlmostEqual(mle(data,cfg)["value"],expected)
        rng = np.random.default_rng(10)
        cloud = rng.normal(size=(47,3))
        cloud[-2:] = cloud[0]
        subset = rng.permutation(47)
        large = Distances(cloud, {**cfg,"distance_tile": 8,"distance_dense_mib": 0})
        small = Distances(cloud, cfg)
        self.assertAlmostEqual(small.mst_energy(subset,1.5),large.mst_energy(subset,1.5),12)
        self.assertEqual(mle(large,cfg)["reason"], "duplicate_points_in_mle_neighbourhood")
        # All cached nearest neighbours can be inside their own component.
        # The algorithm must still discover the true long bridge between islands.
        islands = np.vstack([rng.normal(loc=offset, size=(36, 3)) for offset in (0,100,700)])
        bounded = Distances(islands, {**cfg,"distance_tile": 7,"distance_dense_mib": 0})
        dense = Distances(islands, cfg)
        ids = rng.permutation(len(islands))
        self.assertAlmostEqual(bounded.mst_energy(ids, 1), dense.mst_energy(ids, 1), 10)

    def test_full_text_embedding_reacts_to_reordering(self):
        cfg = configuration({})
        enc = Synthetic("text", cfg)
        first = " ".join("word"+str(i) for i in range(750))
        a, _, pa = encode(enc,first,pool=True)
        parts = first.split()
        parts[600:700] = list(reversed(parts[600:700]))
        b, _, pb = encode(enc," ".join(parts),pool=True)
        self.assertEqual(pa["tokens_covered"],750)
        self.assertEqual(pb["tokens_covered"],750)
        self.assertGreater(cosine_shift(a,b),0)

    def test_identity_shuffle_is_observed_zero(self):
        encoder = Synthetic("text", configuration({}))
        text = "First. Second."
        unchanged = shifts(encoder, text, {"perturbed":"Third. Second.", "shuffled":text})
        self.assertEqual(unchanged["reasons"], [])
        self.assertEqual(unchanged["shuffle"], 0.)
        self.assertTrue(unchanged["e5_coverage"]["shuffled"]["identical_to_original"])
        impossible = shifts(encoder, text, {"perturbed":"Third. Second.", "shuffled":None})
        self.assertIsNone(impossible["shuffle"])


class ResumeTests(unittest.TestCase):
    def test_stop_resume_and_checksum(self):
        cfg = {"measurement": {"phd_min_points":8,"phd_scales":4,"phd_repeats":1,
                               "mle_k":[4],"tts_width":32,"tts_stride":12}}
        text = " ".join(f"word{i}" for i in range(99))
        sample = {"source_id":"example","lang":"en","origin":"human","text":text}
        changes = {("example","human"):{"shuffled":" ".join(text.split()[::-1]),"perturbed":text+" replacement"}}
        def silent(*a,**kw):
            pass
        seen = []
        def stop(stage,done,total,**details):
            seen.append(stage)
            if stage == "measurement.shifts":
                raise InterruptedError()
        with tempfile.TemporaryDirectory() as tmp, patch("transforms.prepare",return_value=changes):
            directory = Path(tmp)
            with self.assertRaises(InterruptedError):
                measure([sample],directory,cfg,progress=stop,synthetic=True)
            out = measure([sample],directory,cfg,progress=silent,synthetic=True)[0]
            self.assertEqual(out["status"],"ok")
            self.assertAlmostEqual(out["tts"],np.mean([w["value"] for w in out["windows"]]))
            with patch("measurement.engine.encoder",side_effect=AssertionError("Unexpected model load")):
                self.assertEqual([out],measure([sample],directory,cfg,progress=silent,synthetic=True))
            path = next(directory.glob("measurement-checkpoints/*/shifts.json"))
            obj = json.loads(path.read_text("utf-8"))
            obj["value"]["shuffle"] = 10
            path.write_text(json.dumps(obj),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"Damaged"):
                measure([sample],directory,cfg,progress=silent,synthetic=True)


if __name__ == "__main__":
    unittest.main()
