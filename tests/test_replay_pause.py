import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from pipeline.io import filehash, read, save
from research_protocol import replay_pause as pause, replay_queue as q
from research_protocol.replay_night import Transfer, process


class Job:
    returncode = 0

    def poll(self):
        return 0


class PauseTest(unittest.TestCase):
    def test_only_finish_active(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}):
            root = Path(tmp)
            b = root / "replay16/batch-v3"
            b.mkdir(parents=True)
            (b.parent / "v42.log").touch()
            order = ["v42", "v19", "v45", "v54", *[f"t{i}" for i in range(21)],
                     "v46", "v07", "v47", *[f"p{i}" for i in range(22)]]
            plan = dict(order=order)
            stages = dict.fromkeys(order[:27], "complete")
            stages.update(v19="incomplete", v45="partial_coverage", v54="partial_coverage",
                          v46="running", v07="running")
            save(b / "plan.json", plan)
            save(b / "status.json", dict(stages=stages))
            jobs = {"v46":Job(), "v07":Job()}
            save(b / "pause-request.json", dict(plan_sha256=filehash(b / "plan.json"),
                 status_sha256=filehash(b / "status.json"), pending=order[27:],
                 pid=os.getpid(), workers=dict.fromkeys(jobs)))
            task = Transfer(plan, stages, jobs.copy())
            calls = []
            def call(log, dst, *args):
                calls.append(log.name)
                if log.name == "analysis.log":
                    save(root / "assessment/replay-analysis-16-v1/latest.json",
                         dict(names=args[3:], snapshot="new"))
                return Job()
            def tick(_):
                self.assertLess(len(calls), 10)
            with (patch.object(q.replay_input, "verify"), patch.object(q, "run_one") as start,
                  patch.object(q, "call", side_effect=call), patch.object(q.time, "sleep", side_effect=tick),
                  patch("research_protocol.replay_continue.coverage_stage", return_value="complete")):
                q.launch(root, recovery=True, takeover=task, drain=True)
            start.assert_not_called()
            self.assertEqual(read(b / "plan.json"), plan)
            self.assertEqual(read(b / "paused.json")["pending"], order[27:])
            result = read(b / "status.json")["stages"]
            self.assertEqual([result[k] for k in jobs], ["complete"] * 2)
            self.assertNotIn("v47", result)
            for k in jobs:
                self.assertEqual(calls.count(k+".log"), 2)
            with self.assertRaises(ValueError):
                pause.pending_after_v7(plan, dict(result, v47="running"))
            with self.assertRaises(ValueError):
                pause.check_transfer(root, task)

    def test_refuse_wrong_start(self):
        with (patch.object(pause, "process", return_value=(8, "S", 1)),
              patch.object(os, "kill") as send, patch.object(os, "pidfd_open", None, create=True)):
            with self.assertRaises(ValueError):
                pause.stop_idle(os.getpid()+10, 7, lambda: None, lambda: None)
            send.assert_not_called()

    @unittest.skipUnless(sys.platform == "linux", "Linux controller on JupyterHub")
    def test_idle_controller_only(self):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
        try:
            for _ in range(100):
                if process(p.pid)[1] == "S":
                    break
                time.sleep(.02)
            start = process(p.pid)[0]
            def fail():
                raise OSError("handoff aborted")
            with self.assertRaises(OSError):
                pause.stop_idle(p.pid, start, lambda: None, fail)
            for _ in range(100):
                if process(p.pid)[1] == "S":
                    break
                time.sleep(.02)
            self.assertIsNone(p.poll())
            pause.stop_idle(p.pid, start, lambda: None, lambda: None)
            self.assertEqual(p.wait(timeout=2), -15)
        finally:
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=3)
