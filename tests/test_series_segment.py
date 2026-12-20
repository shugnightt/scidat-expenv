"""Fixture-only tests for paired segmentation, without networks or model weights."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from measurement.engine import configuration, measure
from pipeline.analysis import MEM_FIELDS, load_observations
from pipeline.archive import MANIFEST
from pipeline.io import canonical, filehash, hexdigest, read, save, table, write_bytes
from pipeline.segment_source import digest
from series import segment


def fixture(root):
    """Make a verified one-language batch. The local balance excludes this pair."""
    run = "example"
    result = root / "runs" / run / "result"
    human = ("information research scientific dictionary experiment. " * 89).strip()
    article = ("variations conclusions observations results processing. " * 42).strip()
    h, g = (hexdigest(t.encode()) for t in (human, article))
    src = dict(source_id="A", lang="en", sha256=h, duplicate_group="A", path="a.txt")
    meta = dict(status="complete", finish_reason="stop")
    cohort = [dict(source_id="A", lang="en", source_sha256=h, article_sha256=g, status="ok", reason=None,
                   source_chars=len(human), generated_chars=len(article), source_path="input/a.txt",
                   article_path="corpus/A.txt", summary_meta=meta, article_meta=meta)]
    inputs = dict(documents=[src])
    cfg = dict(measurement=configuration(dict(device="cpu", tts_workers=1, shift_profiles=["main"])),
               transforms=read(Path(segment.__file__).resolve().parents[1] / "transforms/defaults.json"))
    save(result / "conditions.json", dict(run_id=run, settings=cfg, synthetic=True,
                                          settings_sha256=digest(cfg), dataset_manifest_sha256=digest(inputs)))
    save(result / "input/manifest.json", inputs)
    save(result / "cohort.json", cohort)
    for path, body in (("input/a.txt", human), ("corpus/A.txt", article)):
        write_bytes(result / path, body.encode())
    samples = [dict(lang="en", source_id="A", origin=origin, text=text)
               for origin, text in zip(segment.SIDES, (human, article), strict=True)]
    save(result / "measurements.json", measure(samples, result, cfg, progress=lambda *a, **k: None,
                                               synthetic=True))
    members, _ = load_observations(result)
    table(result / "tables/memberships.csv", MEM_FIELDS, members)
    save(result / "tables/summary.json", [])
    write_bytes(result / "report.html", b"<p>fixture</p>")
    target = root / "exports/example.zip"
    target.parent.mkdir()
    with ZipFile(target, "x") as archive:
        files = []
        for path in sorted(result.rglob("*")):
            if not path.is_file():
                continue
            name = path.relative_to(result).as_posix()
            files.append(dict(path=name, size=path.stat().st_size, sha256=filehash(path)))
            archive.write(path, name)
        archive.writestr(MANIFEST, canonical(dict(run_id=run, schema_version=1, files=files)))
    receipt = dict(boundary="verified_archive_ready", run_id=run, size=target.stat().st_size, sha256=filehash(target))
    save(target.with_suffix(".receipt.json"), receipt)
    save(result.parent / "receipt.json", receipt)
    return result, members


class PairedSegments(unittest.TestCase):
    def test_strict_boundaries(self):
        body = "ё" * 8000
        self.assertEqual(segment._cuts(body, [2000, 2001, 2002, 4001, 4500]), [0, 2001, 4500])
        self.assertEqual(segment._cuts(body, [2000]), [0])
        self.assertEqual(segment._cuts(body, []), [0])
        for ends in ([2000, 1999], [2001, 2001], [8001], [0]):
            with self.assertRaises(ValueError):
                segment._cuts(body, ends)
        with self.assertRaises(ValueError):
            segment._cuts("x" * 2000 + " ", [2001])

    def test_no_paired_segment(self):
        pairs = [[(dict(parent_document_id="h", source_id="A"), "a" * 4002),
                  (dict(parent_document_id="g", source_id="A"), "b" * 2000)]]
        parents, links, samples = segment._split(pairs, {"h": [2001, 4002], "g": [2000]}, "test")
        self.assertEqual([p["full_available"] for p in parents], [2, 0])
        self.assertEqual([p["discarded_chars"] for p in parents], [4002, 2000])
        self.assertEqual((links, samples), ([], []))

    def test_measure_resume_verify(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            result, members = fixture(Path(tmp))
            self.assertEqual(members[0]["reason"], "no_eligible_other_language")
            output = Path(tmp) / "parts"
            original = filehash(result / "measurements.json")
            with self.assertRaises(ValueError):
                segment.process(result, output, synthetic=False)
            rows = segment.process(result, output, synthetic=True)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["source_id"], rows[1]["source_id"])
            self.assertNotEqual(rows[0]["segment_id"], rows[1]["segment_id"])
            self.assertEqual([p["full_available"] for p in read(output / "parents.json")], [2, 1])
            self.assertEqual({p["kept"] for p in read(output / "parents.json")}, {1})
            for row, origin in zip(rows, segment.SIDES, strict=True):
                self.assertEqual((row["parent_id"], row["ordinal"], row["origin"]), ("A", 1, origin))
                self.assertGreater(row["chars"], 2000)
                self.assertEqual(row["sha256"], row["text_sha256"])
                self.assertEqual(row["k"], round(.7 * row["A"]))
            self.assertTrue((output / "profiling/summary.json").is_file())
            with patch.object(segment, "measure", side_effect=AssertionError("unexpected recomputation")):
                self.assertEqual(rows, segment.process(result, output, synthetic=True))
            self.assertEqual(filehash(result / "measurements.json"), original)
            save(output / "links.json", [])
            with self.assertRaisesRegex(ValueError, "Damaged segment batch"):
                segment.process(result, output, synthetic=True)
            write_bytes(result / "corpus/A.txt", b"modified")
            with self.assertRaises(ValueError):
                segment.process(result, output, synthetic=True)

    def test_interruption_and_pairwise_exclusion(self):
        def partial(*args, **kwargs):
            records = measure(*args, **kwargs)
            records[1].update(status="invalid", reason="shuffle:fewer_than_two_sentences", shuffle=None)
            return records

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            result, _ = fixture(Path(tmp))
            output = Path(tmp) / "parts"
            with patch.object(segment, "measure", side_effect=RuntimeError("interrupted")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    segment.process(result, output, synthetic=True)
            self.assertFalse((output / "run-receipt.json").exists())
            with patch.object(segment.segments, "boundary_reader", side_effect=AssertionError("re-split")), \
                    patch.object(segment, "measure", side_effect=partial):
                self.assertEqual(segment.process(result, output, synthetic=True), [])
            rows = segment.process(result, output, synthetic=True, include_invalid=True)
            self.assertEqual([r["status"] for r in rows], ["ok", "invalid"])
            receipt = read(output / "run-receipt.json")
            self.assertEqual((receipt["candidate_pairs"], receipt["accepted_pairs"]), (1, 0))
