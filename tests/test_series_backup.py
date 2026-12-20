"""All fixtures are synthetic, use a temporary workspace and need no API."""
import json
import os
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from generation.records import digest, write_record
from pipeline.io import filehash, hexdigest, save, write_bytes
from series import backup


class PrivateBackup(unittest.TestCase):
    def setUp(self):
        area = tempfile.TemporaryDirectory()
        self.addCleanup(area.cleanup)
        self.root = Path(area.name).resolve()
        self.study = self.root / "studies/demo"
        self.target = self.root / "private/day.zip"
        self.state = {"batches": [{"id": "b01", "status": "done"},
                                  {"id": "b02", "status": "running"}]}
        save(self.study / "state.json", self.state)
        save(self.study / "plan.json", {"seed": 42})
        save(self.study / "quality/b01.json", [{"max_match": 12}])
        save(self.study / "verified/b01.json", {"count": 1})
        save(self.study / "observations/b01.json", {"articles": [], "segments": []})
        save(self.study / "reports/articles.json", {"n": 1})
        save(self.root / "exports/b01.receipt.json", {"size": 20})
        self.segment = self.study / "segments/b01"
        hashes = {}
        for key in backup.SEGMENT_FILES[:-1]:
            path = self.segment / f"{key}.json"
            save(path, {"key": key})
            hashes[key] = filehash(path)
        save(self.segment / "run-receipt.json", {"files": hashes})
        self.article = "Измерения на синтетической статье.".encode()
        for n in (1, 2):
            folder = self.root / "runs" / f"b0{n}" / "result"
            save(folder / "conditions.json", {"synthetic": True})
            save(folder / "input/manifest.json", {"count": 1})
            g = folder / "generation"
            write_record(g / "snapshot.json", {"seed": 42})
            save(g / "sessions" / ("a"*32 + ".json"), {"count": 1})
            for stage in ("summary", "article"):
                p = g / "documents" / hexdigest(b"id") / stage
                write_record(p / "request.json", {"stage_sha256": stage, "payload": {"model": "demo"}})
                write_record(p / "attempt-000001.json",
                             {"stage_sha256": stage, "attempt": 1, "state": "succeeded"})
            if n == 1:
                self.result = folder
                save(folder / "measurements.json", [])
                save(folder / "cohort.json", [dict(article_path="corpus/id.txt", source_id="id",
                                                     article_sha256=hexdigest(self.article))])
                write_bytes(folder / "corpus/id.txt", self.article)
            else:
                write_record(p / "attempt-000001.json",
                             dict(stage_sha256=stage, attempt=1, state="rejected", reason="source_30"))
                self.pending = p / "attempt-000002.json"
                write_record(self.pending, dict(stage_sha256=stage, attempt=2, state="started"))
        for name in (".env", "studies/demo/secret.json", "datasets/b01/texts/1.txt",
                     "runs/b01/result/measurement-checkpoints/test/tts-0000000.json",
                     "studies/demo/reports/articles.html", "exports/b01.zip", "runs/b01/result/input/texts/1.txt",
                     "studies/demo/reports/other.json", "studies/demo/segments/b01/samples.json",
                     "runs/b01/result/implementation/credentials.py", "runs/b01/progress.log",
                     "runs/b01/result/generation/sessions/private.json"):
            write_bytes(self.root / name, b"private-test-key")

    def export(self):
        return backup.create("demo", self.target, self.root)

    def test_roundtrip(self):
        with patch.dict(os.environ, {"LLM_API_KEY": "private-test-key"}):
            info = self.export()
        self.assertEqual(info, backup.verify(self.target, expected_sha256=info["sha256"]))
        self.assertEqual(info["unresolved"], [self.pending.relative_to(self.root).as_posix()])
        self.assertEqual(info["articles"], 1)
        self.assertEqual(info["attempts"], {"succeeded": 3, "rejected": 1, "started": 1})
        if os.name == "posix":
            self.assertEqual(self.target.stat().st_mode & 0o777, 0o600)
        with ZipFile(self.target) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(z.read("runs/b01/result/corpus/id.txt"), self.article)
            self.assertIn("studies/demo/segments/b01/links.json", z.namelist())
            self.assertIn("studies/demo/quality/b01.json", z.namelist())
            self.assertIn("studies/demo/reports/articles.json", z.namelist())
            for name in z.namelist():
                self.assertNotIn(b"private-test-key", z.read(name))
                if name != backup.MANIFEST:
                    self.assertEqual(z.read(name), (self.root / name).read_bytes())
        with self.assertRaises(FileExistsError):
            self.export()
        with self.assertRaises(ValueError):
            backup.verify(self.target, "0"*64)
        self.assertEqual(info["sha256"], filehash(self.target))

    def test_modified_payload_or_extra_entry(self):
        self.export()
        changed = self.root / "changed.zip"
        with ZipFile(self.target) as original, ZipFile(changed, "w") as new:
            for name in original.namelist():
                data = original.read(name)
                new.writestr(name, data if not name.endswith("/corpus/id.txt") else b"x"*len(data))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            backup.verify(changed)
        with ZipFile(self.target, "a") as z:
            z.writestr("extra", b"")
        with self.assertRaisesRegex(ValueError, "manifest"):
            backup.verify(self.target)

    def test_reject_corrupt_evidence(self):
        save(self.pending, {"record": {}, "sha256": "bad"})
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.export()
        self.assertFalse(self.target.exists())

    def test_incomplete_journal(self):
        self.pending.with_name("attempt-000001.json").unlink()
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            self.export()
        self.assertFalse(self.target.exists())

    def test_missing_evidence_for_accepted_text(self):
        source = self.result / "generation/documents" / hexdigest(b"id")
        (source / "article/attempt-000001.json").unlink()
        with self.assertRaisesRegex(ValueError, "Missing article evidence"):
            self.export()
        self.assertFalse(self.target.exists())

    def test_exact_sentence_boundaries_for_quality_replay(self):
        body = dict(text_sha256=hexdigest(self.article), method_sha256=hexdigest(b"test"),
                    spans=[[0, len(self.article.decode())]])
        filename = digest([body["method_sha256"], body["text_sha256"]]) + ".json"
        path = self.result / "sentence-boundaries" / filename
        save(path, dict(body, payload_sha256=digest(body)))
        self.export()
        with ZipFile(self.target) as z:
            self.assertEqual(z.read(path.relative_to(self.root).as_posix()), path.read_bytes())
        save(path, dict(body, payload_sha256="bad"))
        with self.assertRaisesRegex(ValueError, "Sentence checkpoint mismatch"):
            backup.create("demo", self.root / "bad.zip", self.root)

    def test_verify_cli(self):
        status = self.export()
        args = ["series.backup", "--verify", str(self.target), "--sha256", status["sha256"]]
        with patch("sys.argv", args), patch("sys.stdout", new_callable=StringIO) as stdout:
            backup.main()
            self.assertEqual(json.loads(stdout.getvalue()), status)

    def test_bad_segment_receipt(self):
        save(self.segment / "links.json", [])
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.export()
        self.assertFalse(self.target.exists())

    def test_bad_article(self):
        write_bytes(self.result / "corpus/id.txt", b"wrong")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.export()
        self.assertFalse(self.target.exists())

    def test_invalid_or_secret_data(self):
        with self.assertRaises(ValueError):
            backup.create("../demo", self.target, self.root)
        save(self.study / "state.json", dict(self.state, x={"Authorization": "Bearer token"}))
        with self.assertRaisesRegex(ValueError, "Credential"):
            self.export()
        save(self.study / "state.json", dict(self.state, note="unexpected private-test-key"))
        with patch.dict(os.environ, {"LLM_API_KEY": "private-test-key"}):
            with self.assertRaisesRegex(ValueError, "Credential"):
                self.export()
        self.assertFalse(self.target.exists())

    def test_snapshot_retries_change_then_preserves_cutoff(self):
        inventory = backup._inventory
        scans = []

        def concurrent(*args):
            scans.append(1)
            if len(scans) == 2:
                save(self.study / "state.json", dict(self.state, updated=True))
            found = inventory(*args)
            if len(scans) == 4:
                write_record(self.pending, dict(stage_sha256="article", attempt=2, state="succeeded"))
            return found

        with patch.object(backup, "_inventory", side_effect=concurrent):
            info = self.export()
        self.assertEqual(len(scans), 4)
        with ZipFile(self.target) as z:
            self.assertTrue(json.loads(z.read("studies/demo/state.json"))["updated"])
            self.assertEqual(json.loads(z.read(info["unresolved"][0]))["record"]["state"], "started")
        self.assertEqual(json.loads(self.pending.read_bytes())["record"]["state"], "succeeded")

    def test_require_complete_batch_outputs(self):
        for path in (self.study / "observations/b01.json", self.segment / "run-receipt.json"):
            with self.subTest(path=path.name):
                data = path.read_bytes()
                path.unlink()
                try:
                    with self.assertRaises(FileNotFoundError):
                        self.export()
                    self.assertFalse(self.target.exists())
                finally:
                    write_bytes(path, data)

    def test_live_resource_updates_do_not_restart_zip_after_cutoff(self):
        # A long ZIP can span many telemetry ticks. The snapshot must keep
        # the values as of the cutoff even when every write sees a new tick.
        names = ("passport.json", "live.json", "batches.json")
        for name in names:
            save(self.study / "resources" / name, {"tick": 0})
        capture = backup._capture
        calls = []

        def monitor(*args):
            frozen = capture(*args)
            calls.append(1)
            for name in names:
                save(self.study / "resources" / name, {"tick": len(calls)})
            return frozen

        with patch.object(backup, "_capture", side_effect=monitor):
            self.export()
        self.assertEqual(len(calls), 1)
        with ZipFile(self.target) as z:
            for name in names:
                self.assertEqual(json.loads(z.read(f"studies/demo/resources/{name}")), {"tick": 0})
                self.assertEqual(json.loads((self.study / "resources" / name).read_bytes()), {"tick": 1})

    def test_symlink_disallowed(self):
        path = self.study / "selected.json"
        try:
            path.symlink_to(self.root / ".env")
        except OSError:
            # Windows sandboxes may forbid link creation. Exercise the same
            # lstat guard with a synthetic symbolic-link mode.
            with patch.object(Path, "lstat") as lstat:
                lstat.return_value.st_mode = 0o120777
                with self.assertRaisesRegex(ValueError, "regular file"):
                    backup._signature(path)
            return
        with self.assertRaises(ValueError):
            self.export()
        self.assertFalse(self.target.exists())


if __name__ == "__main__":
    unittest.main()
