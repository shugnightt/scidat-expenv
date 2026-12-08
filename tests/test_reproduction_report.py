import csv
import json
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from pipeline.io import filehash, read, save
from research_reproduction.report import build_report


class ReproductionReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)
        save(self.run / "config.json", {"protocol_id": "test", "per_class": 2, "split": "test", "seed": 42})

    def input(self, datasets, smoke=False):
        save(self.run / "summary.json", {"mode": "smoke" if smoke else "research", "datasets": datasets})
        return build_report(self.run)

    def test_empty_report_and_published_missing(self):
        path = self.input({})
        rows = read(path.parent / "comparison.json")
        self.assertEqual(len(rows), 20 * 7 + 18)
        self.assertEqual([x["status"] for x in rows if x["dataset"] == "llmtrace-ru" and
                          x["metric"] == "kl_shuffle"], ["unpublished"])
        self.assertEqual(next(x for x in rows if x["dataset"] == "tweepfake" and
                              x["metric"] == "kl_tts")["status"], "author_dash_short_text")
        html = path.read_text(encoding="utf-8").split('id="table3"')[1].split("</table>")[0]
        self.assertNotIn("9.23", html)
        self.assertEqual(html.count("<td>"), 20 * 6)
        self.assertLess(html.index("TweepFake"), html.index("SemEval24 Mono"))
        self.assertIn('<tr class="additional"><td>LLMTrace (EN)', html)

    def test_signed_and_magnitude_interpretations_for_gritsai(self):
        path = self.input({"hc3": {"metrics": {"delta_shift": -.264, "delta_shift_abs": .264}}})
        items = [r for r in read(path.parent / "comparison.json") if
                 r["dataset"] == "hc3" and r["metric"] == "delta_shift"]
        checks = {r["presentation"]:r["absolute_difference"] for r in items}
        self.assertEqual(checks["magnitude"], 0)
        self.assertAlmostEqual(checks["signed"], .528)
        main = path.read_text(encoding="utf-8").split('id="table3"')[1].split("</table>")[0]
        self.assertIn("-0.264", main)

    def test_figures_signed_comparison_and_exact_rebuild(self):
        dataset = self.run / "datasets" / "llmtrace-en"
        dataset.mkdir(parents=True)
        records = [dict(id=str(n), label=label, phd=phd, tts=tts,
                        perturb_shift=(n+1)*.01, shuffle_shift=0.)
                   for n, (label, phd, tts) in enumerate((
                       ("human", 9., None), ("human", 10., 8.), ("machine", 8., 7.), ("machine", 8., 7.)))]
        df = dataset / "documents.jsonl"
        df.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        data = {"llmtrace-en": {"status": "measured", "source": {"scope": "<test>", "revision": "1"},
                               "documents_sha256": filehash(df),
                               "metrics": {"phd_human": {"mean": 9.5, "std": .5},
                                           "phd_machine": {"mean": 8., "std": 0.},
                                           "delta_shift": -.004, "delta_shift_abs": .004}}}
        html = self.input(data)
        self.assertIn("&lt;test&gt;", html.read_text(encoding="utf-8"))
        results = read(html.parent / "comparison.json")
        shift = next(x for x in results if x["dataset"] == "llmtrace-en" and x["metric"] == "delta_shift")
        self.assertAlmostEqual(shift["absolute_difference"], .00083)
        self.assertAlmostEqual(shift["relative_difference_percent"], .00083 / .00317 * 100)
        self.assertEqual(shift["observed"], -.004)
        images = sorted((html.parent / "figures" / "llmtrace-en").glob("*.svg"))
        self.assertEqual(len(images), 3)
        for path in images:
            self.assertTrue(ElementTree.parse(path).getroot().tag.endswith("svg"))
        class LocalLinks(HTMLParser):
            def handle_starttag(parser, tag, attrs):
                for key, value in attrs:
                    if key not in {"href", "src"} or not value:
                        continue
                    parts = urlsplit(value)
                    if not parts.scheme and parts.path:
                        target = (html.parent / unquote(parts.path)).resolve()
                        self.assertTrue(target.is_relative_to(self.run.resolve()))
                        self.assertTrue(target.is_file(), target)
        LocalLinks().feed(html.read_text(encoding="utf-8"))
        with (images[0].parent / "histograms.csv").open(newline="", encoding="utf-8") as stream:
            bins = list(csv.DictReader(stream))
        self.assertEqual(sum(int(r["count"]) for r in bins if r["label"] == "human" and r["field"] == "tts"), 1)
        hashes = [filehash(p) for p in [html, *images]]
        build_report(self.run)
        self.assertEqual([filehash(p) for p in [html, *images]], hashes)
        self.input(data, smoke=True)
        self.assertTrue(all(x["absolute_difference"] is None for x in read(html.parent / "comparison.json")))
        df.write_text("{}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "disagree"):
            build_report(self.run)
