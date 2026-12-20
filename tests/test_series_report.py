"""Synthetic-only tests for whole, segment and matched views."""
import base64
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from measurement.statistics import index_shuffle
from pipeline.io import canonical, hexdigest
from series import report


def records(name, lang, n, *, parent=None, ordinal=0):
    rows = []
    for side, origin in enumerate(("human", "generated")):
        row = dict(source_id=name, origin=origin, lang=lang, status="ok", measurement_signature="method",
                   tts=7.1 + (n % 4) + .4*side, phd=8.9 + n + side, chars=(2100 if parent else 15000) + 10*n,
                   words=n+250, window_coverage={"n_tokens": 400+n},
                   perturbation=(n+1)*.01*(2 if side else 1),
                   shuffle=.001*(n+1+side)**2, perturbation_trace={"N": 250, "A": 10, "k": 7})
        if parent:
            row.update(parent_id=parent, ordinal=ordinal, segment_id=f"{name}-{origin}")
        rows.append(row)
    return rows


def sample():
    articles = (records("A", "en", 3) + records("B", "en", 5) +
                records("C", "ru", 2) + records("D", "ru", 1) + records("E", "ru", 6))
    fragments = (records("c1", "ru", 4, parent="C", ordinal=1) +
                 records("a1", "en", 6, parent="A", ordinal=1) +
                 records("c2", "ru", 2, parent="C", ordinal=2) +
                 records("b1", "en", 9, parent="B", ordinal=1))
    return articles, fragments


class SeriesReport(unittest.TestCase):
    def test_scopes_and_matched(self):
        full, fragments = sample()
        old = canonical(fragments)
        a, b = report.aggregate(full, fragments)
        self.assertEqual(old, canonical(fragments))
        self.assertEqual([a["stats"][s]["n"] for s in ("ru", "en", "all")], [3, 2, 5])
        self.assertEqual(b["unmatched"], ["D", "E"])
        self.assertEqual(b["stats"]["all"]["n"], 4)
        self.assertEqual(b["matched"]["all"]["n"], 3)
        self.assertEqual(b["stats"]["all"]["parents"], 3)
        self.assertEqual(b["comparison"]["all"]["counts_per_parent"], {"1": 2, "2": 1})
        self.assertEqual(b["comparison"]["all"]["draws"], 5000)
        self.assertEqual(b["comparison"]["ru"]["draws"], 0)
        self.assertAlmostEqual(a["stats"]["all"]["delta"], -math.log(2))
        self.assertAlmostEqual(a["stats"]["all"]["w1_syn"], .044)
        self.assertAlmostEqual(a["stats"]["all"]["w1_tts"], .4)
        self.assertEqual(a["stats"]["all"]["length_auc"], .5)
        self.assertEqual(a["stats"]["all"]["eligible_fraction"], [.7, .7])
        self.assertAlmostEqual(b["comparison"]["all"]["intervals"]["absolute_gain"][0], 0)
        self.assertEqual(b["article_observations_sha256"], hexdigest(canonical(a["observations"])))
        index = index_shuffle([dict(r, source_id=r["segment_id"]) for r in fragments])
        self.assertEqual(b["stats"]["all"]["klshuffle"], index["value"])
        self.assertEqual(b["stats"]["all"]["alignments"], index["alignments"])
        # A tiny sample can yield the same median despite a different ordering.
        self.assertNotEqual(b["stats"]["all"]["alignments"], index_shuffle(fragments)["alignments"])

    def test_missing_and_degenerate(self):
        full, parts = sample()
        full[0].update(status="invalid", reason="missing")
        full[1]["tts"] = None
        for row in full[2:]:
            row.update(tts=6, perturbation=0, shuffle=0, phd=None)
        a, b = report.aggregate(full[:-1], parts)
        self.assertEqual(len(a["excluded"]), 2)
        self.assertEqual(len(b["excluded"]), 1)
        self.assertEqual(a["stats"]["all"]["n"], 3)
        self.assertEqual(a["stats"]["all"]["kltts"], 0)
        self.assertIsNone(a["stats"]["all"]["delta"])
        self.assertIsNone(a["stats"]["all"]["klshuffle"])
        self.assertEqual(a["stats"]["all"]["phd_n"], [0, 0])
        self.assertEqual(a["stats"]["en"]["reason"], "fewer_than_two_pairs")
        self.assertEqual(b["comparison"]["all"]["undefined_draws"]["whole"], 5000)
        empty = report.aggregate([], [])
        for view in empty:
            self.assertEqual(view["stats"]["all"]["n"], 0)
        json.dumps((a, b, empty), allow_nan=False)

    def test_bad_data(self):
        full, parts = sample()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            report.aggregate(full + full[:1], [])
        with self.assertRaisesRegex(ValueError, "length"):
            report.aggregate(full, [dict(parts[0], chars=2000)] + parts[1:])
        with self.assertRaisesRegex(ValueError, "language"):
            report.aggregate(full, [dict(parts[0], lang="en")] + parts[1:])
        with self.assertRaisesRegex(ValueError, "methods"):
            report.aggregate(full, [dict(parts[0], measurement_signature="other")] + parts[1:])

    def test_independent_check_detects_modified_alignment(self):
        def wrong(rows, **kw):
            result = index_shuffle(rows, **kw)
            result["alignments"][17]["value"] += .001
            return result
        with patch.object(report, "index_shuffle", wrong):
            with self.assertRaisesRegex(ValueError, "alignment 17"):
                report.aggregate(*sample())

    def test_html_svg_and_machine_results(self):
        full, parts = sample()
        full[0]["phd"] = None
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            report.publish(out, full, parts[:2], [])
            for stem, kind in (("articles", "whole"), ("segments", "segment")):
                html = (out/f"{stem}.html").read_text(encoding="utf-8")
                data = json.loads((out/f"{stem}.json").read_bytes())
                self.assertEqual(data["observations_sha256"], hexdigest(canonical(data["observations"])))
                self.assertIn("W₁", html)
                self.assertIn("paired" if kind == "segment" else "segments.html", html)
                for k in ("tts", "phd", "shifts", "length"):
                    svg = (out/f"{kind}-{k}.svg").read_bytes()
                    self.assertIn(base64.b64encode(svg).decode(), html)
                self.assertNotIn("NaN", html)
                self.assertNotIn("None", html)


if __name__ == "__main__":
    unittest.main()
