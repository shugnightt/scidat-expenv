"""Simulate Linux scheduling, failures and the independent post-generation audit."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pipeline.io import read, save
from research_protocol import replay_queue as q


class Process:
    def __init__(self, ticks=0, status=0):
        self.ticks = ticks
        self.returncode = status

    def poll(self):
        if self.ticks:
            self.ticks -= 1
            return None
        return self.returncode


class QueueTest(unittest.TestCase):
    def test_registration(self):
        plan = q.registration()
        self.assertEqual(len(plan["conditions"]), 49)
        self.assertEqual(len(set(plan["conditions"].values())), 49)
        for key, parents in q._NEED.items():
            self.assertTrue(set(parents) <= set(map(q.version, q.ORDER[:q.ORDER.index(key)])))
        self.assertEqual(q.classify_failure({"status":"failed","error":"Retry-After"}), "stopped")
        self.assertEqual(q.classify_failure({"status":"failed","error":"Replay answer budget exhausted"}),
                         "incomplete")

    def test_cohort(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.assertFalse(q.generation_done(d))
            rows = [dict(source_id=str(i), status="ok") for i in range(80)]
            save(d / "result/cohort.json", rows)
            self.assertTrue(q.generation_done(d))
            rows[-1]["status"] = "excluded"
            save(d / "result/cohort.json", rows)
            with self.assertRaises(ValueError):
                q.generation_done(d)

    def test_order_and_audit(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(q.os.environ, {}):
            root = Path(tmp)
            folder = root / "replay16"
            folder.mkdir()
            (folder / "v42.log").write_text("ASSESSED\nexit=0\n")
            save(q.summary(root, "v42"), {})
            save(root / "datasets" / q.replay_input.PANEL / "manifest.json", {})
            calls, starts, clock = [], [], [0]

            def launch(root, key, log):
                starts.append(key)
                return Process(1)

            def tick(*_):
                clock[0] += 1
                self.assertLess(clock[0], 50)

            def call(log, dst, *args):
                calls.append((dst.name, list(map(str, args))))
                return Process()

            with (patch.object(q, "ORDER", ("v42","v02","v44")),
                  patch.object(q, "git", return_value="pin"), patch.object(q, "registration", return_value={}),
                  patch.object(q.replay_input, "verify"), patch.object(q, "call", side_effect=call),
                  patch.object(q, "DISK_FLOOR", 0), patch.object(q.time, "sleep", side_effect=tick),
                  patch.object(q, "run_one", side_effect=launch), patch("builtins.print")):
                q.launch(root)
            self.assertEqual(starts, ["v02","v44"])
            self.assertEqual(len([s for _,s in calls if s[0].endswith("replay_audit.py")]), 3)
            self.assertEqual(calls[-1][1][-3:], list(map(q.version, ("v42","v02","v44"))))
            self.assertEqual(set(read(folder / "batch-v1/status.json")["stages"].values()), {"complete"})
