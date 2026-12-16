"""Verify the sealed journals with real isolated replay runners and synthetic replies."""
from contextlib import contextmanager
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4
import zipfile

from pipeline.archive import MANIFEST
from pipeline.io import canonical, filehash, hexdigest, save
from pipeline.iteration import corpus
from pipeline.segment_source import open_parent
from research_protocol.replay_audit import _publish, _restore, _verify
from research_protocol.replay_build import ROOT, configure
from research_protocol.replay_catalog import pair_for

if __package__:
    from .test_replay_middle import fixture
    from .test_replay_retry import Script
else:
    from test_replay_middle import fixture
    from test_replay_retry import Script


def _seal(result, name):
    archive = result.parent / (name + ".zip")
    files = []
    with zipfile.ZipFile(archive, "w") as z:
        for path in sorted(result.rglob("*")):
            if path.is_file():
                member = path.relative_to(result).as_posix()
                files.append(dict(path=member, size=path.stat().st_size, sha256=filehash(path)))
                z.write(path, member)
        z.writestr(MANIFEST, canonical(dict(schema_version=1, run_id=name, files=files)))
    save(archive.with_suffix(".receipt.json"), dict(boundary="verified_archive_ready", run_id=name,
                                                   size=archive.stat().st_size, sha256=filehash(archive)))
    return open_parent(archive)


@contextmanager
def _fixture(key):
    with tempfile.TemporaryDirectory() as temp:
        pair = pair_for(key)
        checkout = Path(temp).resolve() / "code" / pair["id"]
        result = checkout.parent / "result"
        gen = checkout / "generation"
        shutil.copytree(ROOT / "generation", gen, ignore=shutil.ignore_patterns("__pycache__", "test_*"))
        for path in ("prompts/pair.json", "pipeline/iteration.py", "pipeline/segment_source.py",
                     "transforms/dictionaries.py"):
            (checkout / path).parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / path, checkout / path)
        configure(checkout, pair)
        package = "isolated_audit_" + uuid4().hex
        spec = spec_from_file_location(package, gen / "__init__.py")
        mod = module_from_spec(spec)
        sys.modules[package] = mod
        try:
            spec.loader.exec_module(mod)
            runner = import_module(package + ".runner")
            h, s = fixture("ru")
            source = dict(lang="ru", text=h, source_id="private123", path="test.txt",
                          duplicate_group="private123", sha256=hexdigest(h.encode()))
            replies = [s] if pair["kind"] == "summary" else []
            if key == "v57":
                replies.append("Первое предложение.\nВторое предложение.")
            replies.extend([runner.RequestFailure("idle", retryable=True),
                            "## Heading\nRejected body", "Accepted\r\n\r\nresponse."])
            transport = Script(replies)
            cfg = runner.settings(dict(retry_initial_seconds=.001, retry_max_seconds=.002))
            with patch.object(runner, "Synthetic", return_value=transport):
                rows = runner.generate([source], result / "generation", cfg, synthetic=True,
                                       progress=lambda *a, **k: None)
            corpus(result, [source], rows)
            save(result / "conditions.json", {"run_id": pair["id"]})
            save(result / "input/manifest.json", {})
            (result / "input/test.txt").write_bytes(h.encode())
            for path in ("tables/memberships.csv", "tables/summary.json", "report.html", "measurements.json"):
                save(result / path, {})
            yield result, runner, [source], pair, cfg
        finally:
            for name in list(sys.modules):
                if name == package or name.startswith(package + "."):
                    del sys.modules[name]


def _state(folder):
    return {p.relative_to(folder): (p.stat().st_mtime_ns, filehash(p))
            for p in folder.rglob("*") if p.is_file()}


class ReplayAuditTests(unittest.TestCase):
    def test_external_cli_uses_private_runner_without_catalog(self):
        # A previously built checkout may lack the audit script. Its validator
        # is deliberately incompatible with imports of the full replay catalog.
        with _fixture("v57") as data:
            checkout = Path(data[1].__file__).resolve().parents[1]
            # Linux reports only the first absent path component. Create the
            # parent to make the intentionally missing panel unambiguous.
            (checkout.parents[1] / "datasets").mkdir(exist_ok=True)
            local = checkout / "research_protocol"
            local.mkdir()
            for path in ("__init__.py", "replay_input.py", "fresh_input.py"):
                shutil.copyfile(ROOT / "research_protocol" / path, local / path)
            (local / "replay_catalog.py").write_text("raise RuntimeError('wrong catalog')", encoding="utf-8")
            job = subprocess.run([sys.executable, "-B", str(ROOT / "research_protocol/replay_audit.py"),
                                  str(checkout.parents[1]), checkout.name], cwd=checkout,
                                 env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8"),
                                 capture_output=True, encoding="utf-8")
            self.assertNotEqual(job.returncode, 0)
            self.assertNotIn("wrong catalog", job.stderr)
            self.assertIn("fresh80-development-v1", job.stderr)

    def test_direct_brief_and_serial(self):
        for key in ("v29", "v19", "v42", "v57"):
            with self.subTest(key=key), _fixture(key) as data:
                result, runner, sources, pair, cfg = data
                before = _state(result)
                with _seal(result, pair["id"]) as parent, patch("socket.socket", side_effect=AssertionError):
                    report = _verify(parent, *data, synthetic=True)
                self.assertEqual(before, _state(result))
                self.assertEqual(report["rejections"], {"article_markdown_heading": 1})
                self.assertEqual(report["transport_errors"], {"idle": 1})
                self.assertEqual(report["requests"]["summary"], int(key != "v29"))
                self.assertEqual(report["requests"]["opening"], int(key == "v57"))
                self.assertEqual(report["max_answers_per_request"], 2)
                breaks = report["line_breaks"]["ru"]
                self.assertEqual(breaks["article_normalized"]["multiline"], 0)
                self.assertEqual(breaks["article_raw_combined"]["lf"], int(key == "v57"))
                self.assertEqual(breaks["article_raw_combined"]["crlf"], 2)
                self.assertEqual(breaks["article_raw_combined"]["blank_line"], 1)
                target = result.parent / "audit.json"
                _publish(target, report)
                first = target.stat().st_mtime_ns
                _publish(target, report)
                self.assertEqual(target.stat().st_mtime_ns, first)
                self.assertNotIn("private123", target.read_text())
                self.assertNotIn("Accepted", target.read_text())
                with self.assertRaisesRegex(ValueError, "Earlier delivery"):
                    _publish(target, dict(report, documents=0))

    def test_missing_attempt_or_request_never_generates_or_writes(self):
        with _fixture("v42") as (result, runner, sources, pair, cfg):
            folder = next((result / "generation/documents").glob("*/article"))
            for path in reversed(sorted(folder.glob("attempt-*.json"))):
                path.unlink()
                before = _state(result)
                with self.assertRaisesRegex(ValueError, "Offline audit"):
                    _restore(runner, result / "generation", sources, cfg, True)
                self.assertEqual(before, _state(result))
            (folder / "request.json").unlink()
            before = _state(result)
            with self.assertRaisesRegex(ValueError, "Offline audit"):
                _restore(runner, result / "generation", sources, cfg, True)
            self.assertEqual(before, _state(result))

    def test_reject_changed_or_resealed_decision(self):
        with _fixture("v57") as data:
            result, runner, sources, pair, cfg = data
            path = next((result / "generation/documents").glob("*/article/attempt-000002.json"))
            with _seal(result, pair["id"]) as parent:
                row = runner.read_record(path)
                runner.write_record(path, dict(row, reason="article_empty"))
                with self.assertRaisesRegex(ValueError, "differs from ZIP"):
                    _verify(parent, *data, synthetic=True)
            with _seal(result, pair["id"]) as parent:
                with self.assertRaisesRegex(ValueError, "decision mismatch"):
                    _verify(parent, *data, synthetic=True)

    def test_changed_article_or_extra_evidence(self):
        with _fixture("v29") as data:
            result, runner, sources, pair, cfg = data
            with _seal(result, pair["id"]) as parent:
                next((result / "corpus").glob("*.txt")).write_bytes(b"Changed")
                with self.assertRaisesRegex(ValueError, "text changed"):
                    _verify(parent, *data, synthetic=True)
                save(result / "generation/unknown.json", {})
                with self.assertRaisesRegex(ValueError, "inventories differ"):
                    _verify(parent, *data, synthetic=True)
