"""Exercise a one-document top-up and a fully exhausted batch without API access."""
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from pipeline.analysis import load_observations
from pipeline.io import filehash, hexdigest, read, save, write_bytes
from pipeline.iteration import sources_from
from pipeline.segment_source import open_parent
from series import quality, segment
from series.verify import preflight, verify_generation


ROOT = Path(__file__).resolve().parents[1]


def _dataset(dest, sid, *, exhausted):
    if exhausted:
        # Deliberately include the synthetic writer's opening verbatim. Each of the
        # eleven deterministic responses must fail source_30, after a valid summary.
        tag = int(hexdigest(sid.encode())[:8], 16)
        text = " ".join(
            f"In sample {i} the estimated value was {(tag + i * i) % 97} for experimental series {tag}."
            for i in range(1, 42))
    else:
        text = " ".join(
            f"Consider an artificial sequence of measurements in group {i} with two decimal places."
            for i in range(1, 36))
    data = text.encode()
    write_bytes(dest / "a.txt", data)
    doc = dict(source_id=sid, duplicate_group=sid, path="a.txt", lang="en", sha256=hexdigest(data),
               chars=len(text), bytes=len(data))
    save(dest / "manifest.json", dict(schema_version=1, dataset_id="one-en", count=1,
                                     languages={"en": 1}, documents=[doc]))


class SingleBatch(unittest.TestCase):
    def run_batch(self, exhausted):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / "input"
            _dataset(source, "sample", exhausted=exhausted)
            self.assertEqual(preflight(sources_from(source)[1]), 2)
            command = [sys.executable, "-B", "run.py", "start", "--synthetic", "--foreground",
                       "--dataset", str(source), "--run", "one", "--workspace", str(root),
                       "--config", "profiles/final.json"]
            if exhausted:
                # Exercise the same entry point, skipping only the retry timer in this offline child.
                command[2:3] = ["-c", "import run, generation.runner as g; "
                               "g.retry_delay = lambda *a: 0; run.main()"]
            env = dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", SCIDAT_PROFILE="1")
            env.pop("LLM_API_KEY", None)
            launch = subprocess.run(command, cwd=ROOT, env=env, timeout=180, capture_output=True,
                                    text=True, encoding="utf-8", errors="replace")
            self.assertEqual(launch.returncode, 0, launch.stderr + launch.stdout)
            result = root / "runs/one/result"
            archive = root / "exports/one.zip"
            before = filehash(archive)
            with open_parent(archive) as parent:
                self.assertEqual(parent.run_id, "one")
                self.assertTrue(parent.conditions["synthetic"])
            check = verify_generation(result)
            self.assertEqual(check["attempts"], 12 if exhausted else 2)
            self.assertEqual(check["usable"], {"en": int(not exhausted), "ru": 0})
            events = quality.audit(result)
            self.assertEqual(len(events), 1)
            self.assertEqual(len(events[0]["attempts"]), check["attempts"])
            members, records = load_observations(result)
            with redirect_stdout(StringIO()):
                parts = segment.process(result, root / "segments", synthetic=True, include_invalid=True)
            if exhausted:
                self.assertEqual(check["counts"]["source_30"], 11)
                self.assertEqual(events[0]["reason"], "delivery_exhausted_article_11_source_30")
                self.assertEqual(records, {})
                self.assertEqual(parts, [])
            else:
                self.assertEqual(events[0]["status"], "ok")
                self.assertEqual(members[0]["reason"], "no_eligible_other_language")
                self.assertEqual(len(records), 2)
                self.assertTrue(all(r["status"] == "ok" for r in records.values()))
                self.assertEqual(len(parts), 2)
                self.assertEqual({p["origin"] for p in parts}, {"human", "generated"})
                self.assertTrue(all(p["parent_id"] == "sample" and p["status"] == "ok" for p in parts))
            self.assertEqual(filehash(archive), before)
            self.assertEqual(read(result.parent / "receipt.json")["sha256"], before)

    def test_single_language_top_up(self):
        self.run_batch(False)

    def test_all_assignments_exhausted(self):
        self.run_batch(True)
