"""Synthetic fixtures only. Verify the release-to-report boundary and disclosure limits."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pipeline.io import filehash, hexdigest, save
from research_protocol import replay_analysis as ra, replay_report as report

if __package__:
    from . import test_replay_analysis as fixture
else:
    import test_replay_analysis as fixture


RUNS = ["replay16-v42-80-v1", "replay16-v09-80-v1"]


class ReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "assessment" / ra.VERSION
        roles, docs = {}, []
        for i in range(80):
            sid = f"confidential-source-{i:02d}"
            lang, q, sha = ("ru", "en")[i % 2], 1 + i // 16, hexdigest(sid.encode())
            roles[sid] = dict(lang=lang, quintile=q, group=sid, h=sha, panel=ra.replay_input.PANEL)
            docs.append(dict(source_id=sid, lang=lang, quintile=q, sha256=sha, duplicate_group=sid))
        manifest = dict(dataset_id=ra.replay_input.PANEL, documents=docs)
        save(self.root / "datasets" / ra.replay_input.PANEL / "manifest.json", manifest)
        for i, run in enumerate(RUNS, 1):
            fixture.release(self.root, manifest, run, i)
        verifier = patch.object(ra.replay_input, "verify", return_value=roles)
        verifier.start()
        self.addCleanup(verifier.stop)

    def update(self, names):
        with redirect_stdout(io.StringIO()):
            return ra.launch(self.root, names)

    def test_one_release_then_every_combination(self):
        self.update(RUNS[:1])
        path = report.launch(self.root)
        self.assertEqual(path, self.out / "report.html")
        first = path.read_text(encoding="utf-8")
        self.assertIn("нужна вторая", first)
        self.assertEqual(first.count("<svg "), 9)
        snap = self.update(RUNS)
        html = report.launch(self.root).read_text(encoding="utf-8")
        self.assertEqual(html.count("<svg "), 18)
        self.assertEqual(html.count('<polyline class="human"'), 18)
        self.assertEqual(html.count('<polyline class="generated"'), 18)
        self.assertEqual(html.count("<details>"), 2)
        self.assertEqual(html.count('class="yes"'), sum(int(c["beats_both"]) +
                         int(c["common_beats_both"]) for c in snap["cells"]))
        for text in ("V9", "V42", "ALL · 80 пар", "RU · 40 пар", "EN · 40 пар", "Замена слов",
                     "Перестановка предложений", 'href="#plot-1"', 'id="plot-1"', "множественные"):
            self.assertIn(text, html)
        for text in ("<script", "http://", "https://", "confidential-source", "Generated example",
                     "text_sha256", "assessment/", str(self.root), *RUNS):
            self.assertNotIn(text, html)
        for name in RUNS:
            for scope in ra.SCOPES:
                self.assertIn(report._triple(snap["releases"][name][scope]), html)
        self.assertEqual(html, report.launch(self.root).read_text(encoding="utf-8"))

    def test_optional_audit_binding_and_allow_list(self):
        snap = self.update(RUNS)
        audit = dict(run_id=RUNS[0], schema=1, documents=80, languages={"ru": 40, "en": 40},
                     archive_sha256=snap["provenance"][RUNS[0]]["archive"],
                     states=dict(succeeded=160, rejected=3, failed=2, started=1),
                     requests=dict(summary=80, article=80), attempts=166,
                     first_answer_accepted=dict(summary=80, article=78),
                     rejections={"<script>confidential</script>": 3})
        path = self.root / "checks" / (RUNS[0] + "-delivery.json")
        save(path, audit)
        html = report.launch(self.root).read_text(encoding="utf-8")
        self.assertIn("Проверка выдачи", html)
        self.assertIn("<td>160</td><td>158</td><td>3</td><td>3</td><td>166</td>", html)
        self.assertNotIn("confidential", html)
        save(path, dict(audit, archive_sha256="wrong"))
        with self.assertRaisesRegex(ValueError, "delivery audit"):
            report.launch(self.root)

    def test_corruption_cannot_replace_report(self):
        snap = self.update(RUNS)
        path = report.launch(self.root)
        sha = filehash(path)
        latest = self.out / "latest.json"
        bad = next(c for c in snap["cells"] if c["ru"] != c["en"])
        bad["beats_both"] = not bad["beats_both"]
        saved = latest.read_bytes()
        save(latest, snap)
        with self.assertRaisesRegex(ValueError, "sealed snapshot"):
            report.launch(self.root)
        with self.assertRaisesRegex(ValueError, "grid comparison"):
            report._grid(snap)
        latest.write_bytes(saved)
        folder = self.root / "assessment" / RUNS[0] / "whole"
        for filename in ("summary.json", "observations.jsonl"):
            target = folder / filename
            raw = target.read_bytes()
            target.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                report.launch(self.root)
            target.write_bytes(raw)
            self.assertEqual(filehash(path), sha)


class DensityTest(unittest.TestCase):
    def test_reflection_and_degenerate_values(self):
        for field in ("tts", "shuffle"):
            data = {("ALL", field, side): [0.] * 80 for side in report.ORIGINS}
            x, width = report._scale({"a": data}, field)
            y = report._density(x, [0.] * 40, width, field != "tts")
            self.assertTrue(np.all(np.isfinite(y)))
            area = np.sum((y[:-1] + y[1:]) / 2 * np.diff(x))
            self.assertAlmostEqual(area, 1, delta=.002)
            if field == "shuffle":
                self.assertEqual(x[0], 0.)

    def test_strict_wins_are_not_per_axis_ties(self):
        names = ["a", "b"]
        rows = [dict(ru=i, en=j, n=80, kl_tts=.3, common_kl_tts=.4, delta=.2,
                     abs_delta=.2, kl_shuffle=.3, beats_both=False, common_beats_both=False)
                for i in names for j in names]
        rows[1].update(kl_tts=.2, delta=-.1, abs_delta=.1, kl_shuffle=.2, beats_both=True)
        s = dict(names=names, cells=rows, comparison_tolerance=ra.TOL,
                 releases={n: {"ALL": rows[0]} for n in names})
        self.assertEqual(report._wins(report._grid(s).values()), (1, 0, 0))
        rows[1]["kl_shuffle"] = .3 - 1e-14
        with self.assertRaisesRegex(ValueError, "grid comparison"):
            report._grid(s)


if __name__ == "__main__":
    unittest.main()
