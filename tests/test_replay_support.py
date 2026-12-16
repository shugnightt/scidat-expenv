from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pipeline.io import filehash, save
from research_protocol import replay_support as job


class Warmup(unittest.TestCase):
    def test_build_only_future_checkouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "replay16/batch-v1"
            panel = root / "datasets" / job.replay_input.PANEL / "manifest.json"
            save(panel, {})
            plan = job.registration()
            plan["manifest"] = filehash(panel)
            save(folder / "plan.json", plan)
            stages = dict(v42="anchor", v02="running")
            save(folder / "status.json", dict(stages=stages))
            def prepare(base, key):
                name = job.version(key)
                (base / "code" / name).mkdir(parents=True)
                save(base / "checks" / (name+"-code.json"), dict(source="pin", git_head=key))
            with (patch.object(job, "prepare", side_effect=prepare),
                  patch.object(job, "git", return_value="pin"), patch.object(job, "DISK_FLOOR", 0),
                  patch.object(job.replay_input, "verify"), patch("builtins.print")):
                first = job.prebuild(root)
                self.assertEqual(len(first["copies"]), 41)
                self.assertFalse(set(first["copies"]) & set(job.ORDER[:3]))
                self.assertEqual(job.prebuild(root), first)
                self.assertFalse(job.prebuild(root, dependent=True)["copies"])
                stages.update(v42="complete", v02="complete", v44="complete")
                save(folder / "status.json", dict(stages=stages))
                self.assertEqual(set(job.prebuild(root, dependent=True)["copies"]), set(job._NEED))
                plan["conditions"]["v10"] = "different"
                save(folder / "plan.json", plan)
                with self.assertRaises(ValueError):
                    job.prebuild(root)
