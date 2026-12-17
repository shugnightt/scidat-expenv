import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from measurement import engine
from measurement.profiles import metric_profiles
from pipeline.io import canonical, filehash, hexdigest, lock, read, save, write_bytes
from research_protocol import supplementary_measure as runner
from research_protocol import supplementary_idle as idle
from research_reproduction import experiment
from research_reproduction.sampling import select


class SupplementaryMeasureTest(unittest.TestCase):
    def setUp(self):
        area = tempfile.TemporaryDirectory()
        self.addCleanup(area.cleanup)
        root = Path(area.name)
        self.run_dir = root / "extra-pan"
        self.anchor = root / "anchor"
        self.shared = root / "replay.lock"
        self.slug = "pan24"
        self.folder = self.run_dir / "datasets" / self.slug
        self.folder.mkdir(parents=True)

    def fixture(self, small=False):
        cfg = experiment.effective_config(experiment.PACKAGE / "protocol.json", [self.slug],
                                          "smoke" if small else "research", "synthetic" if small else "live")
        cfg.update(split="bootstrap", protocol_id=runner.SCOPE + "-pan24", selection_seed=20261213)
        cfg["measurement"]["tts_workers"] = 1
        code = dict(experiment.code_identity(), config_sha256=hexdigest(canonical(cfg)))
        save(self.run_dir / "code.json", code)
        save(self.run_dir / "config.json", cfg)
        # All rows are constructed in memory. One short document tests scientific missingness.
        n = cfg["per_class"]
        sentence = "The researcher returned to the small river to measure the water level after the rain. "
        rows = [dict(id=str(i), language="en", split=cfg["split"], label="human" if i < n else "machine",
                     text=str(i) + (" " + sentence * (10+i) if small and i else " text. More text."))
                for i in range(2*n)]
        selected, stats, issues = select(rows, self.slug, dict(cfg, seed=cfg["selection_seed"]), self.folder)
        stats["selection_scope"] = runner.SCOPE
        sample = self.folder / "sample.jsonl"
        write_bytes(sample, b"".join(canonical(r)+b"\n" for r in selected))
        manifest = dict(dataset=self.slug, status="prepared", source={"scope": "test fixture"},
                        statistics=stats, issues=issues, split="bootstrap", per_class=n,
                        seed=cfg["selection_seed"], sample_sha256=filehash(sample),
                        documents=[{k:v for k,v in r.items() if k != "text"} for r in selected])
        manifest["manifest_sha256"] = hexdigest(canonical(manifest))
        save(self.folder / "manifest.json", manifest)
        save(self.run_dir / "freeze.json", dict(manifest_sha256=manifest["manifest_sha256"],
             code_sha256=code["sha256"], config_sha256=code["config_sha256"]))
        method = engine.identity(engine.configuration(cfg), synthetic=True)
        method.update(metrics=sorted(runner.FINAL), transformations=cfg["transforms"])
        if not small:
            # Only the read-only admission gate is exercised with this local stand-in.
            method["mode"] = "live"
        save(self.anchor / runner.METHOD, method)
        profiles = metric_profiles(cfg, synthetic=small)
        save(self.anchor / "conditions.json", {"metric_profiles": profiles})
        pin = patch.object(runner, "V10_SIGNATURE", engine.digest(method))
        pin.start()
        self.addCleanup(pin.stop)
        return cfg, manifest, method, profiles

    def execute(self, check=False):
        return runner.execute(self.run_dir, self.anchor, self.shared, check)

    def test_check_only_and_busy_never_use_model(self):
        self.fixture()
        with patch.object(engine, "identity", side_effect=AssertionError), patch.object(experiment, "measure") as m:
            self.assertEqual(self.execute(True), 0)
            self.assertFalse(self.shared.exists())
            with lock(self.shared):
                self.assertEqual(self.execute(), 75)
            m.assert_not_called()
        self.assertFalse((self.run_dir / "measurement-status.json").exists())

    def test_idle_guard(self):
        root = self.run_dir.parent
        batch = root / "replay16/batch-v3"
        folder = root / "lab/runs/replay16-v04-80-v1"
        save(batch / "status.json", {"stages":{"v04":"running"}})
        with patch.object(idle.shutil, "disk_usage") as disk:
            disk.return_value.free = 64 * 1024**3
            self.assertFalse(idle.generation_window(root))
            for done in (59, 60):
                entry = dict(stage="generation", total=80, status="running", done=done,
                             counters={"active_requests": 20})
                write_bytes(folder / "progress.log", canonical(entry) + b"\n")
                self.assertEqual(idle.generation_window(root), done < 60)
            save(batch / "status.json", {"stages":{"v04":"stopped"}})
            with self.assertRaises(RuntimeError):
                idle.generation_window(root)

    def paused_fixture(self, stages=None, order=None):
        batch = self.run_dir.parent / "replay16/batch-v3"
        if stages is None:
            stages = dict(v19="incomplete", v45="partial_coverage", v46="complete",
                          v07="complete", v08="missing_parent")
        if order is None:
            order = ["v19", "v45", "v46", "v07", "v08", "v47", "v09"]
        save(batch / "plan.json", dict(order=order))
        save(batch / "status.json", dict(stages=stages))
        save(batch / "paused.json", dict(state="paused", pending=["v47", "v09"],
             plan_sha256=filehash(batch / "plan.json"), status_sha256=filehash(batch / "status.json"),
             reason="requested"))
        return batch

    @patch.object(idle.shutil, "disk_usage")
    def test_idle_only_on_verified_pause(self, disk):
        disk.return_value.free = 64 * 1024**3
        root = self.run_dir.parent
        batch = self.paused_fixture()
        marker, status = batch / "paused.json", batch / "status.json"
        seal, stages = read(marker), read(status)["stages"]
        self.assertTrue(idle.generation_window(root))
        for update in (dict(state="draining"), dict(status_sha256="0"*64), dict(plan_sha256="0"*64),
                       dict(pending=[]), dict(pending=["v09", "v47"]), dict(pending=["v47"])):
            save(marker, dict(seal, **update))
            self.assertFalse(idle.generation_window(root))
        write_bytes(marker, b"{")
        self.assertFalse(idle.generation_window(root))
        for stage in ("running", "preparing", "assessing", "auditing", "unknown"):
            self.paused_fixture(dict(stages, v07=stage))
            self.assertFalse(idle.generation_window(root))
        self.paused_fixture(dict(stages, v99="complete"))
        self.assertFalse(idle.generation_window(root))
        self.paused_fixture(order=[*stages, "v07", "v47", "v09"])
        self.assertFalse(idle.generation_window(root))
        self.paused_fixture()
        marker.unlink()
        self.assertFalse(idle.generation_window(root))
        save(status, dict(stages=dict(stages, v47="complete", v09="complete")))
        self.assertTrue(idle.generation_window(root))

    def test_paused_prefill_reuses_verified_checkpoints_and_seals(self):
        frozen = self.fixture(small=True)
        self.paused_fixture()
        checkpoint = engine.checkpoint

        def available():
            return idle.generation_window(self.run_dir.parent)

        def cached(directory, name, dependency_hash, calculate, previous=None):
            return checkpoint(directory, name, dependency_hash, lambda: self.fail("cache miss: "+name), previous)

        with patch.object(idle.shutil, "disk_usage") as disk, patch.object(runner, "frozen", return_value=frozen), \
                patch("run.runtime_environment"), patch.object(engine, "identity", return_value=frozen[2].copy()), \
                contextlib.redirect_stderr(io.StringIO()):
            disk.return_value.free = 64 * 1024**3
            self.assertTrue(idle.prefill(self.run_dir, *frozen[:2], available))
            with patch.object(engine, "checkpoint", side_effect=cached) as check:
                self.assertEqual(runner.execute(self.run_dir, self.anchor, self.shared,
                                 prefill=lambda *a: idle.prefill(*a, available)), 0)
                self.assertTrue(check.called)
            self.assertTrue(self.run_dir.with_suffix(".zip").is_file())
            self.assertTrue(self.run_dir.with_suffix(".receipt.json").is_file())

    def test_prefill_yields_and_resumes(self):
        cfg, manifest, method, profiles = frozen = self.fixture(small=True)
        with patch.object(runner, "frozen", return_value=frozen), patch("run.runtime_environment"), \
                patch.object(engine, "identity", return_value=method.copy()), contextlib.redirect_stderr(io.StringIO()):
            checks = iter((True, False))
            def execute(available):
                return runner.execute(self.run_dir, self.anchor, self.shared,
                                      prefill=lambda *a: idle.prefill(*a, available))
            self.assertEqual(execute(lambda: next(checks)), 75)
            self.assertFalse((self.run_dir / "measurement-status.json").exists())
            self.assertEqual(execute(lambda: True), 0)
            self.assertTrue(self.run_dir.with_suffix(".zip").is_file())

    def test_reject_modified_documents_method_and_seal(self):
        self.fixture()
        sample = self.folder / "sample.jsonl"
        original = sample.read_bytes()
        sample.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "sample failed"):
            self.execute(True)
        sample.write_bytes(original)
        anchor = self.anchor / "conditions.json"
        save(anchor, {"metric_profiles": {}})
        with self.assertRaisesRegex(ValueError, "V10 method"):
            self.execute(True)
        seal = self.run_dir / "freeze.json"
        save(seal, dict(read(seal), manifest_sha256="0"*64))
        with self.assertRaisesRegex(ValueError, "Unregistered panel"):
            self.execute(True)

    def test_synthetic_live_guard_archive_and_common_support(self):
        cfg, manifest, method, profiles = frozen = self.fixture(small=True)
        with self.assertRaisesRegex(ValueError, "Supplementary protocol"):
            self.execute(True)
        # Bypass only the production gates. Use the actual synthetic encoders, shifts,
        # measurement shards, summarizer, audit, report renderer and ZIP verification.
        with patch.object(runner, "frozen", return_value=frozen), patch("run.runtime_environment"), \
                patch.object(engine, "identity", return_value=method.copy()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.execute(), 0)
            audit = read(self.run_dir / "report/supplementary-audit.json")
            self.assertEqual(audit["full"]["n"], [2,2])
            self.assertEqual(audit["common"]["n"], [1,2])
            self.assertEqual(audit["common"]["n_index"], 1)
            self.assertEqual(audit["selection_seed"], 20261213)
            self.assertNotIn("Состав официальных тестов", (self.run_dir / "report/index.html").read_text("utf-8"))
            archive = self.run_dir.with_suffix(".zip")
            sha = filehash(archive)
            with patch.object(experiment, "measure", side_effect=AssertionError):
                self.assertEqual(self.execute(), 0)
                self.assertEqual(filehash(archive), sha)
                shard = self.folder / "observations/kl_tts.jsonl"
                shard.write_bytes(shard.read_bytes() + b"\n")
                with self.assertRaisesRegex(ValueError, "Shard integrity"):
                    self.execute()


if __name__ == "__main__":
    unittest.main()
