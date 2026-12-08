import hashlib
import math
import unittest
from unittest.mock import patch

import numpy as np

from measurement.geometry import seed_for
from research_reproduction.topology import aggregate_topology, default_config, topology_document


class Cloud:
    def __init__(self, points):
        self.points = points

    def tokens(self, text):
        return self.points, {"device": "cpu", "n_tokens": len(self.points),
                             "tokens_covered": len(self.points),
                             "input_sha256": hashlib.sha256(text.encode()).hexdigest()}


class ReproductionTopology(unittest.TestCase):
    def setUp(self):
        self.cfg = default_config()

    def test_exact_mst_and_window_estimator_on_line(self):
        # In one dimension the length of an MST is exactly max(x) - min(x).
        x = np.arange(100, dtype=float) ** 1.15
        row = topology_document(Cloud(x[:, None]), "line", ["kl_tts"], self.cfg, 811)
        fit = row["windows"][0]
        slopes = []
        sizes = list(range(40, 100, 8))
        self.assertEqual(fit["sizes"], sizes)
        for i, round_ in enumerate(fit["rounds"]):
            rng = np.random.default_rng(seed_for(fit["seed"], "independent_round", i))
            lengths = [[np.ptp(x[rng.choice(len(x), size, replace=False)]) for _ in range(7)]
                       for size in sizes]
            np.testing.assert_allclose(round_["energies"], lengths, rtol=2e-14)
            a, b = np.log(sizes), np.log(np.median(lengths, axis=1))
            slopes.append(np.dot(a - a.mean(), b - b.mean()) / np.sum((a - a.mean()) ** 2))
        self.assertAlmostEqual(row["tts"], 1 / (1 - np.mean(slopes)), places=12)

    def test_global_estimator_independent_of_missing_window(self):
        x = np.arange(68, dtype=float)[:, None]
        for method in ("scidat_full", "gritsai_notebook"):
            cfg = {**self.cfg, "phd_estimator": method}
            result = topology_document(Cloud(x), "short", ["phd_machine", "kl_tts"], cfg, 99)
            self.assertEqual(result["phd_fit"]["estimator"], method)
            self.assertGreater(result["phd"], 0)
            self.assertIsNone(result["tts"])
            self.assertEqual(result["windows"], [])
        cfg = {**self.cfg, "phd_estimator": "gritsai_notebook"}
        row = topology_document(Cloud(x[:46]), "46", ["phd_human"], cfg, 99)
        self.assertIsNone(row["phd"])
        self.assertEqual(row["phd_reason"], "insufficient_distinct_phd_scales")
        fit = topology_document(Cloud(x[:47]), "47", ["phd_human"], cfg, 99)["phd_fit"]
        self.assertEqual(fit["sizes"], list(range(40, 47)))

    def test_global_fit_includes_all_tokens(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(130, 3))
        row = topology_document(Cloud(x), "full", ["phd_human", "kl_tts"], self.cfg, 99)
        self.assertEqual(row["phd_fit"]["scales"][-1]["n"], len(x))
        self.assertEqual([(w["start"], w["end"]) for w in row["windows"]], [(0, 100), (30, 130)])
        self.assertAlmostEqual(row["tts"], np.mean([w["value"] for w in row["windows"]]))
        rerun = topology_document(Cloud(x), "full", ["kl_tts"], self.cfg, 99)
        self.assertEqual(row["windows"], rerun["windows"])

    def test_zero_energy_preserves_missing_and_positions(self):
        row = topology_document(Cloud(np.zeros((135, 2))), "flat", ["phd_machine", "kl_tts"],
                                self.cfg, 1)
        self.assertEqual([w["start"] for w in row["windows"]], [0, 32, 35])
        self.assertEqual(row["tts_reason"], "invalid_tts_window")
        self.assertEqual(row["phd_reason"], "nonpositive_phd_energy")
        self.assertIsNone(row["phd"])
        self.assertIsNone(row["tts"])
        self.assertTrue(all(w["reason"] == "nonpositive_phd_energy" for w in row["windows"]))

    def test_estimates_for_each_metric_can_run_alone(self):
        x = np.arange(100.)[:, None]
        with patch("measurement.geometry.phd", side_effect=AssertionError):
            row = topology_document(Cloud(x), "line", ["kl_tts"], self.cfg, 19)
            self.assertNotIn("phd", row)
        with patch("measurement.tts.fit_window", side_effect=AssertionError):
            row = topology_document(Cloud(x), "line", ["phd_human"], self.cfg, 19)
            self.assertNotIn("tts", row)

    def test_directed_kl_on_unequal_class_counts(self):
        cfg = {**self.cfg, "bins": 2, "pseudocount": 1.0}
        rows = [{"label": "human", "tts": t, "phd": p} for t, p in ((1, 2), (1, 4), (3, None))]
        rows += [{"label": "machine", "tts": 3, "phd": 7}, {"label": "machine", "tts": 3}]
        result = aggregate_topology(rows, cfg)
        self.assertEqual(result["tts_edges"], [1., 2., 3.])
        self.assertEqual(result["phd_human"], {"n": 2, "mean": 3., "std": 1.})
        self.assertEqual(result["tts_count"], {"human": 3, "machine": 2})
        p, q = (3/5, 2/5), (1/4, 3/4)
        h_m = sum(a * math.log(a/b) for a, b in zip(p, q))
        m_h = sum(b * math.log(b/a) for a, b in zip(p, q))
        self.assertAlmostEqual(result["kl_tts"], abs(h_m - m_h))
        self.assertAlmostEqual(result["kl_human_machine"], h_m)
        self.assertAlmostEqual(result["kl_machine_human"], m_h)

    def test_identical_data_opposing_masses_and_empty_class(self):
        for pair in ((3, 3), (3, 9)):
            rows = [{"label": label, "tts": v} for label, v in zip(("human", "machine"), pair)]
            self.assertAlmostEqual(aggregate_topology(rows, self.cfg)["kl_tts"], 0)
        self.assertIsNone(aggregate_topology(rows[:1], self.cfg)["kl_tts"])
        for value in (float("inf"), float("nan"), -1, 0):
            with self.assertRaises(ValueError):
                aggregate_topology([{"label": "machine", "tts": value}], self.cfg)


if __name__ == "__main__":
    unittest.main()
