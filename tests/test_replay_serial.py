"""Fresh V57 tests. Exercise the installed scheduler without a model or network."""
import importlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZipFile

from generation.records import digest, read_record, save, write_record
from pipeline import archive
from research_protocol import materialize, replay_retry, replay_serial, serial

if __package__:
    from .test_replay_retry import Script
else:
    from test_replay_retry import Script


ROOT = materialize.ROOT
PAIR = dict(replay_serial.ARMS["v57"], id="replay16-v57-80-v1", key="v57")
SRC = dict(source_id="sample", text="private-token " * 120, lang="en")
BRIEF = "Content: short **task**.\nProfile: technical."
OPENING = "First part.\n  Literal {text}."
ENDING = "An ending."
BAD = "## Heading\nBody."


class FreshSerialTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.checkout = Path(temp.name) / "study"
        self.output = Path(temp.name) / "result" / "generation"
        gen = self.checkout / "generation"
        shutil.copytree(ROOT / "generation", gen,
                        ignore=shutil.ignore_patterns("__pycache__", "test_*"))
        for path in ("prompts/pair.json", "pipeline/iteration.py", "pipeline/segment_source.py"):
            (self.checkout / path).parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / path, self.checkout / path)
        materialize.wide(self.checkout, "wide-low", inherit=False)
        materialize.isolate_screening(self.checkout)
        materialize.discovery_order(self.checkout)
        replay_retry.install(self.checkout)
        replay_serial.install(self.checkout)
        save(self.checkout / "prompts/pair.json", PAIR)
        name = "serial_generation_" + uuid4().hex
        spec = spec_from_file_location(name, gen / "__init__.py")
        package = module_from_spec(spec)
        sys.modules[name] = package
        self.addCleanup(self.unload, name)
        spec.loader.exec_module(package)
        self.runner = importlib.import_module(name + ".runner")
        self.render = importlib.import_module(name + ".study_render")

    @staticmethod
    def unload(name):
        for key in list(sys.modules):
            if key == name or key.startswith(name + "."):
                del sys.modules[key]

    def generate(self, *answers):
        script = self.script = Script(answers)
        config = dict(retry_initial_seconds=.001, retry_max_seconds=.002)
        with patch.object(self.runner, "Synthetic", return_value=script):
            rows = self.runner.generate([SRC], self.output, config,
                                        synthetic=True, progress=lambda *a, **k: None)
        self.assertFalse(script.replies)
        return rows[0]

    def attempts(self, stage):
        return sorted(self.output.glob("documents/*/" + stage + "/attempt-*.json"))

    def test_exact_messages_independent_brief_and_no_reuse(self):
        original = serial.proposal()
        self.assertEqual(digest(original), replay_serial.HISTORICAL_SHA)
        for stage in ("summary", "article", "continuation", "delivery"):
            self.assertEqual(PAIR[stage], original[stage])
        self.assertNotIn("parent", PAIR)
        with self.assertRaises(ValueError):
            self.render.validate_pair(dict(PAIR, writer="max"))
        with self.assertRaises(ValueError):
            replay_serial.install(self.checkout)
        row = self.generate(BRIEF, OPENING, ENDING)
        self.assertEqual([s for s, _ in self.script.calls], ["summary", "opening", "article"])
        for stage, payload in self.script.calls:
            prompt = payload["messages"][-1]["content"]
            self.assertEqual("private-token" in prompt, stage == "summary")
            self.assertEqual("short **task**" in prompt, stage != "summary")
            self.assertEqual("First part. Literal {text}." in prompt, stage == "article")
            self.assertEqual(payload["reasoning_effort"], "low")
        self.assertEqual(row["article"], "First part. Literal {text}. An ending.")
        self.assertEqual(row["article_meta"]["boundary"], len("First part. Literal {text}."))
        self.assertEqual(row, self.generate())
        self.assertEqual(len(self.script.calls), 0)

    def test_independent_rejections_and_recovery(self):
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.generate(BRIEF, BAD, OPENING, BAD, RuntimeError("interrupted"))
        row = self.generate(ENDING)
        self.assertEqual([s for s, _ in self.script.calls], ["article"])
        self.assertEqual([len(self.attempts(k)) for k in ("summary", "opening", "article")], [1, 2, 3])
        for stage in ("opening", "article"):
            history = [read_record(f) for f in self.attempts(stage)]
            self.assertEqual(history[0]["reason"], stage + "_markdown_heading")
            self.assertEqual(history[0]["response"]["raw"], BAD)
            self.assertEqual(history[-1]["state"], "succeeded")
        self.assertEqual(self.generate(), row)
        bad = self.attempts("opening")[0]
        write_record(bad, dict(read_record(bad), reason="opening_empty"))
        with self.assertRaisesRegex(ValueError, "decision mismatch"):
            self.generate()

    def test_check_delivery_at_join(self):
        row = self.generate(BRIEF, "Here", "is your text:", "we describe the result.")
        self.assertEqual(row["article"], "Here we describe the result.")
        self.assertEqual(read_record(self.attempts("article")[0])["reason"], "article_chat_wrapper")
        self.assertEqual(self.generate(), row)

    def test_full_synthetic_panel(self):
        sources = [dict(SRC, source_id=f"id-{i}", lang="ru" if i % 2 else "en") for i in range(80)]
        rows = self.runner.generate(sources, self.output, {}, synthetic=True, progress=lambda *a, **k: None)
        self.assertEqual([r["source_id"] for r in rows], [r["source_id"] for r in sources])
        self.assertTrue(all(r["status"] == "ok" and len(r["article_meta"]["parts"]) == 2 for r in rows))
        self.assertEqual([len(self.attempts(k)) for k in ("summary", "opening", "article")], [80] * 3)
        receipt = json.loads(next(self.output.glob("sessions/*.json")).read_bytes())
        self.assertLessEqual(receipt["peak_active_requests"], 20)

    def test_verified_zip_contains_opening_and_every_attempt(self):
        row = self.generate(BRIEF, BAD, OPENING, BAD, ENDING)
        result = self.output.parent
        name = "synthetic-serial-test"
        meta = row["article_meta"]
        member = dict(source_id=SRC["source_id"], article_path="corpus/sample.txt",
                      article_sha256=meta["sha256"], article_meta=meta)
        save(result / "conditions.json", dict(implementation=[], run_id=name))
        save(result / "input/manifest.json", dict(documents=[]))
        save(result / "cohort.json", [member])
        (result / "corpus").mkdir()
        (result / member["article_path"]).write_bytes(row["article"].encode())
        # Exercise the production archive whitelist with empty synthetic reporting fixtures.
        names = ["execution.json", "measurements.json", "measurement-checkpoints/method.json",
                 "report.html", "target-comparison.json", "target-comparison.csv", *archive.CHART_FILES]
        names += ["tables/" + k for k in (
            "summary.json", "summary.csv", "memberships.csv", "windows.csv", "histogram.csv",
            "documents.csv", "distributions.json", "profile-summary.csv", "profile-summary.json",
            "profile-memberships.csv", "profile-alignments.json", "dose-analysis.json",
            "dose-documents.csv", "dose-report.html")]
        for f in names:
            save(result / f, {})
        with ZipFile(archive.build(result, name, result.parent / "exports")) as z:
            archive.verify(z)
            parent = SimpleNamespace(files=set(z.namelist()), json=lambda p: json.loads(z.read(p)),
                                     bytes=z.read)
            evidence = {p.relative_to(result).as_posix()
                        for p in (self.output / "documents").rglob("*.json")}
            self.assertEqual(len(evidence), 8)
            self.assertTrue(evidence <= parent.files)
            self.render.verify_delivery(parent, member)
            meta["boundary"] += 1
            with self.assertRaises(ValueError):
                self.render.verify_delivery(parent, member)


if __name__ == "__main__":
    unittest.main()
