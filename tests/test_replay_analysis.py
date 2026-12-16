"""Entirely synthetic 40 + 40 fixtures with real ZIPs, receipts and assessment files."""
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from pipeline.archive import MANIFEST
from pipeline.io import canonical, filehash, hexdigest, read, save, write_bytes
from pipeline.segment_source import open_parent
from research_protocol import replay_analysis as ra
from research_protocol.assessment import pack, report, statistics


def release(root, manifest, name, arm, *, changed_h=False):
    files = {"conditions.json": canonical(dict(run_id=name, dataset_id=ra.replay_input.PANEL,
                                               synthetic=False)),
             "input/manifest.json": canonical(manifest), "report.html": b"<html></html>",
             "tables/memberships.csv": b"source_id,status\n"}
    cohort, original, rows = [], [], []
    for i, d in enumerate(manifest["documents"]):
        sid = d["source_id"]
        g = f"Generated example {i} from {name}".encode()
        hpath, gpath = f"input/{sid}.txt", f"corpus/{sid}.txt"
        files[hpath], files[gpath] = sid.encode(), g
        cohort.append(dict(source_id=sid, lang=d["lang"], status="ok", reason=None,
                           source_sha256=d["sha256"], article_sha256=hexdigest(g),
                           source_path=hpath, article_path=gpath))
        for side in ra.ORIGINS:
            is_h = side == "human"
            diff = (1 if changed_h and i == 0 else 0) if is_h else arm
            x = dict(source_id=sid, origin=side, lang=d["lang"], status="ok", reason=None,
                     text_sha256=d["sha256"] if is_h else hexdigest(g), measurement_signature="sig",
                     tts=7.101 + i**2/1751 + diff*(i % 7)/173, phd=5.1, mle=21.5,
                     shuffle=.003*(1 + (i*3 + diff) % 17),
                     perturbation=(.01 + .05*(i % 2))*(1 + diff/(i+2)),
                     shift_profiles={}, token_coverage={"n_tokens": 386 + i},
                     window_coverage={"n_windows": 10 + i})
            original.append(x)
            rows.append(pack(x, sid, d["quintile"]))
    source = root / "lab/runs" / name / "result/input/manifest.json"
    write_bytes(source, files["input/manifest.json"])
    refs = []
    for scope, n in ra.SCOPES.items():
        s = statistics([r for r in rows if scope == "ALL" or r["lang"].upper() == scope])
        refs.append(dict(scope=scope, n_pairs=n, kltts=s["kl_tts"], delta_shift=s["delta"],
                         klshuffle_index=s["kl_shuffle"], kl_h_to_g=s["forward"],
                         kl_g_to_h=s["reverse"], wasserstein_tts=s["wasserstein"]))
    files["cohort.json"] = canonical(cohort)
    files["measurements.json"] = canonical(original)
    files["tables/summary.json"] = canonical(refs)
    archive = root / "lab/exports" / (name + ".zip")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "w") as z:
        for path, data in files.items():
            z.writestr(path, data)
        checks = [dict(path=p, size=len(b), sha256=hexdigest(b)) for p, b in files.items()]
        z.writestr(MANIFEST, canonical(dict(schema_version=1, run_id=name, files=checks)))
    save(archive.with_suffix(".receipt.json"), dict(boundary="verified_archive_ready", run_id=name,
                                                   size=archive.stat().st_size, sha256=filehash(archive)))
    with open_parent(archive) as parent, redirect_stdout(io.StringIO()):
        report(rows, root / "assessment" / name / "whole", parent.lineage, refs)
    return rows


class Analysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.base = Path(tmp.name)
        cls.roles = {}
        docs = []
        for i in range(80):
            sid = f"p{i:02d}"
            lang, q, sha = ("ru", "en")[i % 2], 1 + i // 16, hexdigest(sid.encode())
            cls.roles[sid] = dict(lang=lang, quintile=q, group=sid, h=sha, panel=ra.replay_input.PANEL)
            docs.append(dict(source_id=sid, lang=lang, quintile=q, sha256=sha, duplicate_group=sid))
        cls.manifest = dict(dataset_id=ra.replay_input.PANEL, documents=docs)
        save(cls.base / "datasets" / ra.replay_input.PANEL / "manifest.json", cls.manifest)
        cls.samples = {k: release(cls.base, cls.manifest, k, i) for i, k in enumerate(("a", "b"), 1)}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "study"
        shutil.copytree(self.base, self.root)
        self.out = self.root / "assessment" / ra.VERSION
        patcher = patch.object(ra.replay_input, "verify", return_value=self.roles)
        self.verify = patcher.start()
        self.addCleanup(patcher.stop)

    def test_snapshot_growth_replay_and_match_to_full_recomputation(self):
        first = ra.launch(self.root, ["a"])
        self.verify.assert_called_once_with(self.root.resolve())
        second = ra.launch(self.root, ["a", "b"])
        self.assertEqual(second, ra.launch(self.root, ["a", "b"]))
        self.assertEqual(second, read(self.out / "latest.json"))
        self.assertEqual(first, read(self.out / "snapshots" / first["snapshot"] / "results.json"))
        self.assertEqual(len(second["cells"]), 4)
        for k, file, count in (("cells.csv", "latest.csv", 4), ("releases.csv", "latest-releases.csv", 6)):
            self.assertEqual(second["csv_sha256"][k], filehash(self.out / file))
            with (self.out / file).open(encoding="utf-8", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), count)
        for cell in second["cells"]:
            group = [r for lang in ("ru", "en") for r in self.samples[cell[lang]] if r["lang"] == lang]
            expected = statistics(group)
            for k in ra.POINTS:
                self.assertAlmostEqual(cell["w1" if k == "wasserstein" else k], expected[k], places=12)
            h, g = [[r["tts"] for r in group if r["origin"] == o] for o in ra.ORIGINS]
            value = ra.tts_histogram(h, g, edges=second["common_edges"])["profiles"][0]["value"]
            self.assertAlmostEqual(cell["common_kl_tts"], value, places=12)

    def test_bad_ids_and_wrong_panel(self):
        for names in ([], ["a", "a"], ["../a"]):
            with self.assertRaises(ValueError):
                ra.launch(self.root, names)
        self.verify.return_value = dict(self.roles, p00=dict(self.roles["p00"], h="bad"))
        with self.assertRaisesRegex(ValueError, "registration"):
            ra.launch(self.root, ["a"])
        self.assertFalse((self.out / "latest.json").exists())

    def test_loss_of_one_parent_never_rebalances(self):
        folder = self.root / "assessment/b/whole"
        changed = [dict(r, official=r["source_id"] != "p00") for r in self.samples["b"]]
        with redirect_stdout(io.StringIO()):
            report(changed, folder, read(folder / "summary.json")["input"])
        with self.assertRaisesRegex(ValueError, "80 registered pairs"):
            ra.launch(self.root, ["a", "b"])

    def test_archived_observations_and_receipts(self):
        folder = self.root / "assessment/b/whole"
        rows = [dict(r) for r in self.samples["b"]]
        rows[1]["tts"] += .25
        with redirect_stdout(io.StringIO()):
            report(rows, folder, read(folder / "summary.json")["input"])
        with self.assertRaisesRegex(ValueError, "differ from the archive"):
            ra.launch(self.root, ["b"])
        ra.launch(self.root, ["a"])
        previous = filehash(self.out / "latest.json")
        with (self.root / "lab/exports/a.zip").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "archive changed"):
            ra.launch(self.root, ["a"])
        self.assertEqual(filehash(self.out / "latest.json"), previous)

    def test_independently_valid_but_different_human_measurement(self):
        release(self.root, self.manifest, "b", 2, changed_h=True)
        with self.assertRaisesRegex(ValueError, "Human texts or whole measurements changed"):
            ra.launch(self.root, ["a", "b"])
        self.assertFalse((self.out / "latest.json").exists())


if __name__ == "__main__":
    unittest.main()
