"""Synthetic replay inputs only. No model, server or retained research data."""
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pipeline.io import filehash, hexdigest, read, save
from research_protocol import replay_stability as rs

if __package__:
    from .test_replay_analysis import release
else:
    from test_replay_analysis import release


class Comparisons(unittest.TestCase):
    def test_strict_joint_is_paired_signed_and_excludes_the_point(self):
        x = np.array([[.2, -.3, .4]] * 6)
        a = np.array([[.4, .5, .6]] * 6)
        b = a.copy()
        a[1, 0] = x[1, 0] + rs.TOL
        b[2, 1] = -.28
        b[3, 2] = .4
        a[4] = [.1, -.2, .3]
        result = rs._describe(x, {"a": a}, (a, b))
        self.assertTrue(result["both_point"])
        self.assertEqual(result["both"], 1)
        self.assertEqual(result["versus"]["a"]["joint"], 3)
        self.assertEqual(result["versus"]["a"]["reverse"], 1)
        self.assertAlmostEqual(result["versus"]["a"]["gain"]["abs_delta"]["point"], .2)
        self.assertEqual(result["metrics"]["delta"]["q"], [-.3] * 3)
        self.assertEqual(result["metrics"]["abs_delta"]["q"], [.3] * 3)


class Bootstrap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.base = Path(tmp.name)
        docs, cls.roles = [], {}
        for i in range(80):
            sid = f"p{i:02d}"
            lang, q, sha = ("ru", "en")[i % 2], 1 + i // 16, hexdigest(sid.encode())
            cls.roles[sid] = dict(lang=lang, quintile=q, group=sid, h=sha, panel=rs.replay_input.PANEL)
            docs.append(dict(source_id=sid, lang=lang, quintile=q, sha256=sha, duplicate_group=sid))
        manifest = dict(dataset_id=rs.replay_input.PANEL, documents=docs)
        save(cls.base / "datasets" / rs.replay_input.PANEL / "manifest.json", manifest)
        cls.a, cls.b, cls.c, cls.other = map(rs.version, ("v42", "v02", "v11", "v29"))
        cls.rows = {k: release(cls.base, manifest, k, i + 1)
                    for i, k in enumerate((cls.a, cls.b, cls.c, cls.other))}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "study"
        shutil.copytree(self.base, self.root)
        self.source = self.root / "assessment" / rs.ra.VERSION
        self.out = self.root / "assessment" / rs.VERSION / "snapshots"
        self.verify = self.enterContext(patch.object(rs.replay_input, "verify", return_value=self.roles))

    def test_full_draws_on_two_arms_and_independent_resample(self):
        data = rs.ra.launch(self.root, [self.b, self.a])
        report = rs.launch(self.root)
        self.assertTrue(report["common_checked_at_creation"])
        self.assertEqual(report["repeats"], 5000)
        self.assertEqual(report["names"], [self.a, self.b])
        self.assertEqual(report["baselines"], [self.a, self.b])
        here = self.out / "v42-v02"
        parents = read(here / "grid-roster.json")["parents"]
        with np.load(here / "grid.npz") as grid, np.load(here / "languages.npz") as monolingual:
            w, x = grid["weights"], grid["values"]
            self.assertEqual(x.shape, (4, 5001, 5))
            self.assertEqual(w.shape, (5001, 80))
            for lang in ("ru", "en"):
                for q in range(1, 6):
                    mask = [p["lang"] == lang and p["quintile"] == q for p in parents]
                    self.assertTrue((w[:, mask].sum(1) == 8).all())
            loc = {p["source_id"]: i for i, p in enumerate(parents)}
            for scope in ("RU", "EN", "ALL"):
                rows = [dict(r, occurrence=k) for r in self.rows[self.a]
                        if scope == "ALL" or r["lang"].upper() == scope
                        for k in range(w[47, loc[r["source_id"]]])]
                score = rs.lg.native(rows)[1:]
                scores = x[0][:, [4, 1, 2]] if scope == "ALL" else monolingual[scope][0]
                np.testing.assert_allclose(scores[47], score, atol=1e-12, rtol=0)
                ref = report["releases"][self.a][scope]
                for i, metric in enumerate(rs.lg.KEYS):
                    r = ref["metrics"][metric]
                    self.assertAlmostEqual(r["point"], data["releases"][self.a][scope][metric], places=12)
                    np.testing.assert_allclose(r["q"], np.quantile(scores[1:, i], [.025, .5, .975]))
            for mode, col in rs.MODES.items():
                triple = np.abs(x[:, 1:, [col, 1, 2]])
                c = report["cells"][1][mode]
                both = triple[1] + 1e-12 < np.minimum(triple[0], triple[3])
                self.assertEqual(c["both"], int(both.all(1).sum()))
                for name, ix in ((self.a, 0), (self.b, 3)):
                    win = (triple[1] + 1e-12 < triple[ix]).all(1)
                    self.assertEqual(c["versus"][name]["joint"], int(win.sum()))

    @patch.object(rs.lg, "REPEATS", 12)
    def test_prefix_reuse_growth_and_extra_arms(self):
        rs.ra.launch(self.root, [self.a])
        first = rs.launch(self.root)
        self.assertEqual(first["baselines"], [self.a])
        self.assertNotIn("both", first["cells"][0]["own"])
        old = self.out / "v42/results.json"
        sha = filehash(old)
        rs.ra.launch(self.root, [self.a, self.other])
        with patch.object(rs.lg, "evaluate", side_effect=AssertionError("Recomputation")):
            self.assertEqual(rs.launch(self.root), first)
        rs.ra.launch(self.root, [self.c, self.other, self.a])
        later = rs.launch(self.root)
        self.assertFalse(later["common_checked_at_creation"])
        self.assertEqual(later["snapshot"], "v42-v11")
        self.assertEqual(len(later["cells"]), 4)
        self.assertEqual(sha, filehash(old))
        with (self.out / "v42-v11/languages.npz").open("ab") as f:
            f.write(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed stability snapshot"):
            rs.launch(self.root)

    @patch.object(rs.lg, "REPEATS", 8)
    def test_bad_seal_and_bad_native_cell_detected_without_publication(self):
        data = rs.ra.launch(self.root, [self.a, self.b])
        data["cells"][1]["delta"] += .001
        save(self.source / "latest.json", data)
        with self.assertRaisesRegex(ValueError, "Unverified replay snapshot"):
            rs.launch(self.root)
        save(self.source / "snapshots" / data["snapshot"] / "results.json", data)
        with self.assertRaisesRegex(ValueError, "Replay point mismatch"):
            rs.launch(self.root)
        self.assertFalse((self.out / "v42-v02").exists())

    def test_certification_and_fixed_list(self):
        rs.ra.launch(self.root, [self.other])
        with self.assertRaisesRegex(ValueError, "No completed condition"):
            rs.launch(self.root)
        rs.ra.launch(self.root, [self.a])
        self.verify.return_value = dict(self.roles, p00=dict(self.roles["p00"], h="bad"))
        with self.assertRaisesRegex(ValueError, "registration changed"):
            rs.launch(self.root)
        self.verify.return_value = self.roles
        with (self.root / "lab/exports" / (self.a + ".zip")).open("ab") as f:
            f.write(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed certified"):
            rs.launch(self.root)


if __name__ == "__main__":
    unittest.main()
