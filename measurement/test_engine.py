import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .encoders import Synthetic, blocks, encode
from .engine import configuration, measure, shifts
from .geometry import Distances, cosine_shift, mle, windows
from .tts import fit_window


class GeometryTests(unittest.TestCase):
    def test_authors_window_estimator_on_fixed_cloud(self):
        # CPU reference evaluated with the frozen pilot notebook kernel.
        points = np.random.default_rng(3).normal(size=(100, 12)).astype(np.float32)
        cfg = configuration({})
        fit, _ = fit_window((points, 5649113135555292126, cfg, False))
        self.assertEqual(fit["sizes"], list(range(40, 100, 8)))
        self.assertEqual([len(r["energies"]) for r in fit["rounds"]], [8] * 3)
        self.assertTrue(all(len(draws) == 7 for r in fit["rounds"] for draws in r["energies"]))
        np.testing.assert_allclose([r["slope"] for r in fit["rounds"]],
                                   [0.8943417745356727, 0.9050576489501736, 0.9010546033823785],
                                   rtol=0, atol=1e-12)
        self.assertAlmostEqual(fit["value"], 10.0151571681461, places=10)
        self.assertEqual(windows(99, 100, 32), [])
        self.assertEqual(windows(100, 100, 32), [(0, 100)])
        self.assertEqual(windows(133, 100, 32), [(0, 100), (32, 132), (33, 133)])
        flat, _ = fit_window((np.zeros_like(points), 1, cfg, False))
        self.assertIsNone(flat["value"])
        self.assertEqual(flat["reason"], "nonpositive_phd_energy")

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
    def test_profiled_workers_equal_unprofiled_on_native_protocol(self):
        from pipeline.profiling import recording, collect
        cfg = {"measurement": {"tts_workers": 2}}
        text = " ".join(f"w{i}" for i in range(133))
        sample = {"source_id": "s", "origin": "human", "lang": "en", "text": text}
        changes = {("s", "human"): {"perturbed": text + " extra", "shuffled": text}}
        with tempfile.TemporaryDirectory() as tmp, patch("transforms.prepare", return_value=changes):
            root = Path(tmp)
            def run(folder):
                return measure([sample], root / folder, cfg, synthetic=True, progress=lambda *a, **kw: None)
            with recording(root / "timed/profiling", attempt=1):
                timed = run("timed")
            self.assertEqual(timed, run("plain"))
            summary = collect(root / "timed/profiling")
            windows_timed = [r for r in summary["operations"] if r["name"] == "measurement.tts.window"]
            self.assertEqual(sum(r["completed"] for r in windows_timed), 3)
            timing = json.loads(next((root / "timed/profiling/window-timings").rglob("*.json")).read_text("utf-8"))
            self.assertEqual(len(timing["windows"]), 3)
            self.assertEqual(len(timing["windows"][0]["rounds"][0]["draw_ns"]), 8)

    def test_stop_resume_and_checksum(self):
        cfg = {"measurement": {"phd_min_points":8,"phd_scales":4,"phd_repeats":1,
                               "mle_k":[4],"tts_width":32,"tts_stride":12,
                               "tts_phd_min_points":8,"tts_workers":1}}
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
            # A different grid needs only the encoder and window geometry. Parent
            # checksums are verified and copied into the new, self-contained run.
            import measurement.engine as engine
            with patch("measurement.engine.phd", side_effect=AssertionError("Unnecessary global PHD")), \
                 patch("measurement.engine.encoder", wraps=engine.encoder) as loaded:
                other = {"measurement": {**cfg["measurement"], "tts_stride": 6}}
                child = measure([sample],directory / "child",other,progress=silent,
                                synthetic=True,previous=directory)[0]
                self.assertEqual([call.args[0] for call in loaded.call_args_list], ["token"])
                self.assertEqual(out["fits"], child["fits"])
                self.assertEqual(out["shuffle"], child["shuffle"])
                self.assertGreater(len(child["windows"]), len(out["windows"]))
                details = child["windows"][0]["fit"]
                stored = json.loads((directory / "child" / details["details_file"]).read_text("utf-8"))
                self.assertTrue(stored["value"][details["details_index"]]["fit"]["rounds"][0]["energies"])
            path = next(directory.glob("measurement-checkpoints/*/shifts.json"))
            obj = json.loads(path.read_text("utf-8"))
            obj["value"]["shuffle"] = 10
            path.write_text(json.dumps(obj),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"Damaged"):
                measure([sample],directory,cfg,progress=silent,synthetic=True)


if __name__ == "__main__":
    unittest.main()
