import tempfile
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline.io import canonical, filehash, hexdigest, read, save
from research_reproduction import experiment, export
from research_reproduction.sampling import checked_manifest, prepare_dataset, published_test, select
from research_reproduction.smoke import fixture


class SamplingTest(unittest.TestCase):
    def test_published_partition_requires_exact_native_membership(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "publisher.jsonl"
            row = {"id": "p", "label": "human", "text": "source", "split": "unspecified"}
            path.write_bytes(canonical({"id": "p", "label": "human", "text_sha256": hexdigest(b"source")}))
            digests = {path.name: filehash(path)}
            spec = {"file": path.name, "revision": "test fixture", "sha256": filehash(path),
                    "source_url": "fixture:author-manifest"}
            self.assertEqual(list(published_test([row], root, spec, digests))[0]["split"], "test")
            for change in ({"split":"train"}, {"text":"other"}, {"label":"machine"}, {"id":"missing"}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    list(published_test([{**row, **change}], root, spec, digests))

    def test_strict_sampling_and_counts(self):
        cfg = {"seed": 42, "per_class": 3, "split": "test"}
        rows = [{"id": str(i), "text": "x" * (i+1), "language": "en",
                 "label": "human" if i % 2 else "machine", "split": "train" if i < 6 else "test"}
                for i in range(34)]
        with tempfile.TemporaryDirectory() as work:
            samples, stats, issues = select(iter(rows), "gpt2", cfg, work)
            self.assertFalse(issues)
            self.assertEqual(len(samples), 6)
            self.assertEqual({r["split"] for r in samples}, {"test"})
            self.assertEqual(len({r["id"] for r in samples}), 6)
            self.assertEqual(stats["eligible_test"], {"human": 14, "machine": 14})
            self.assertEqual(stats["source"]["characters"]["human"]["median"], 18)
            self.assertEqual(select(iter(rows), "gpt2", cfg, work)[0], samples)
            self.assertNotEqual(select(rows, "gpt2", {**cfg, "seed": 99}, work)[0], samples)
            short, _, reason = select(rows[:9], "gpt2", cfg, work)
            self.assertEqual(short, [])
            self.assertEqual(len(reason), 2)
            with self.assertRaisesRegex(ValueError, "Repeated"):
                select(rows + [rows[-1]], "gpt2", cfg, work)

    def test_changed_release_sample_or_manifest(self):
        cfg = {"seed": 42, "per_class": 2, "split": "test"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slug = "llmtrace-en"
            fixture(root / "inputs", slug)
            raw, dest = root / "inputs" / slug, root / "output" / slug
            frozen = prepare_dataset(slug, raw, dest, cfg)
            old_input = (raw / "test.jsonl").read_bytes()
            (raw / "test.jsonl").write_bytes(old_input.replace(b"river", b"stream"))
            with self.assertRaisesRegex(ValueError, "source changed"):
                prepare_dataset(slug, raw, dest, cfg)
            save(dest / "manifest.json", {**frozen, "documents": frozen["documents"][1:]})
            with self.assertRaisesRegex(ValueError, "manifest failed"):
                checked_manifest(dest)
            save(dest / "manifest.json", frozen)
            (dest / "sample.jsonl").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "sample failed"):
                checked_manifest(dest)


class WorkflowTest(unittest.TestCase):
    def test_public_cli_smoke_recovery_and_standalone_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--run", "tiny", "--output-root", tmp]
            command = [sys.executable, "-B", "-m", "research_reproduction"]
            def invoke(stage, *extra):
                result = subprocess.run([*command, stage, *args, *extra], cwd=experiment.PACKAGE.parent,
                                        capture_output=True, encoding="utf-8", errors="replace")
                self.assertEqual(result.returncode, 0, (result.stdout, result.stderr))
                return result
            finished = invoke("smoke", "--dataset", "llmtrace-en", "--config",
                              str(experiment.PACKAGE/"protocol-historical.json"))
            run = Path(tmp) / "tiny"
            self.assertIn('"stage": "topology"', finished.stderr)
            self.assertIn('"stage": "shifts"', finished.stderr)
            self.assertIn('"checkpoints_written": 8', finished.stderr)
            self.assertEqual(read(run / "progress.json")["dataset_statuses"], {"llmtrace-en": "measured"})
            original = experiment.frozen_summary(run)
            self.assertEqual(original["datasets"]["llmtrace-en"]["requested_metrics"], list(experiment.METRICS))
            first_html = filehash(run / "report" / "index.html")
            cache = next((run / "datasets" / "llmtrace-en" / "cache").rglob("kl_tts.json"))
            digest = filehash(cache)
            cache.unlink()
            invoke("measure", "--metric", "kl_tts")
            self.assertEqual(filehash(cache), digest)
            self.assertEqual(experiment.frozen_summary(run), original)
            invoke("report")
            self.assertEqual(filehash(run / "report" / "index.html"), first_html)
            target = Path(tmp) / "report.zip"
            receipt = export.build(run, target, 0)
            manifest = export.verify(target)
            self.assertEqual(receipt, read(target.with_suffix(".receipt.json")))
            files = {record["path"] for record in manifest["files"]}
            self.assertIn("report/stability.csv", files)
            self.assertIn("datasets/llmtrace-en/documents.jsonl", files)
            self.assertNotIn("datasets/llmtrace-en/sample.jsonl", files)
            self.assertFalse(any("/cache/" in name for name in files))
            self.assertEqual(export.build(run, target, 0), receipt)

    def test_resume_and_incremental_metric(self):
        slug = "llmtrace-en"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            run.mkdir()
            cfg = experiment.initialize(run, experiment.PACKAGE / "protocol-historical.json", [slug], "smoke", "synthetic")
            fixture(root / "data", slug)
            self.assertFalse(experiment.prepare(run, cfg, root / "data", [slug]))
            experiment.measure(run, cfg, [slug], ["delta_shift"])
            one = experiment.summarize(run, cfg)["datasets"][slug]
            self.assertIsNotNone(one["metrics"]["delta_shift"])
            self.assertIsNone(one["metrics"]["kl_shuffle"])
            dest = run / "datasets" / slug
            previous = {p: filehash(p) for p in (dest / "cache").rglob("*.json")}
            experiment.measure(run, cfg, [slug], ["kl_shuffle"])
            joined = experiment.summarize(run, cfg)["datasets"][slug]
            self.assertEqual(one["metrics"]["delta_shift"], joined["metrics"]["delta_shift"])
            self.assertIsNotNone(joined["metrics"]["kl_shuffle"])
            self.assertEqual(previous, {p: filehash(p) for p in previous})
            self.assertIn("shuffling", read(next((dest / "cache").rglob("kl_shuffle.json")))["result"])
            with patch("research_reproduction.shifts.ShiftEngine", side_effect=AssertionError("cache miss")):
                experiment.measure(run, cfg, [slug], ["kl_shuffle", "delta_shift"])
            self.assertEqual(experiment.summarize(run, cfg)["datasets"][slug], joined)
            damaged = next((dest / "cache").rglob("delta_shift.json"))
            original_hash = filehash(damaged)
            record = read(damaged)
            record["result"]["perturb_shift"] = 1.8
            save(damaged, record)
            with self.assertRaisesRegex(ValueError, "damaged"):
                experiment.summarize(run, cfg)
            broken_hash = filehash(damaged)
            experiment.measure(run, cfg, [slug], ["delta_shift"])
            self.assertEqual(filehash(damaged), original_hash)
            preserved = list(damaged.parent.glob("delta_shift.damaged-*"))
            self.assertEqual(len(preserved), 1)
            self.assertEqual(filehash(preserved[0]), broken_hash)
            progress = read(run / "progress.json")
            self.assertEqual((progress["checkpoints_cached"], progress["checkpoints_written"]), (3, 1))

    def test_independent_metric_on_partial_dependency_failure(self):
        class Engine:
            def measure(self, text, lang, seed, metrics):
                if "kl_shuffle" in metrics:
                    raise FileNotFoundError("missing SaT assets")
                return {"perturb_shift": .3}
        values, errors = experiment.document_results(Engine(), experiment.SHIFTS, {},
                                                     {"text": "Text.", "language": "en"},
                                                     dict.fromkeys(experiment.SHIFTS), 42)
        self.assertEqual(values["delta_shift"]["perturb_shift"], .3)
        self.assertIn("SaT", errors["kl_shuffle"])
