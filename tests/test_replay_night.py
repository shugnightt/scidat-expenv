"""Offline tests for the amended batch. No requests to a model."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from pipeline.io import filehash, read, save
from research_protocol import replay_night as n, replay_queue as q, replay_middle as m


def prefix():
    return dict(v42="complete", v02="complete", v44="complete", v10="complete",
                v19="incomplete", v29="complete", v11="running")


class Job:
    def __init__(self, rc=0):
        self.returncode = rc

    def poll(self):
        return self.returncode


class NightTest(unittest.TestCase):
    def test_amendment(self):
        initial = q.registration()
        plan = n.amend(prefix())
        self.assertEqual(len(plan["order"]), 50)
        self.assertEqual(plan["order"][7:9], ["v19b", "v53"])
        self.assertEqual(plan["combinations"]["v21"], ["v19b", "v10"])
        self.assertEqual(plan["aliases"]["v18"], "v17b")
        for key in set(initial["order"]) & set(plan["order"]):
            self.assertEqual(initial["conditions"][key], plan["conditions"][key])
        for key, old in m.REVISED.items():
            a, b = map(q.pair_for, (old, key))
            self.assertNotEqual(a["id"], b["id"])
            self.assertNotEqual(a["summary"], b["summary"])
            self.assertEqual(a["article"], b["article"])
        with self.assertRaises(ValueError):
            n.amend(dict(prefix(), v19="complete"))

    def test_inherit_and_resume_only_once(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}):
            root = Path(tmp)
            work = root / "replay16/batch-v2"
            save(root / "datasets" / q.replay_input.PANEL / "manifest.json", {})
            stages = prefix()
            pins = {}
            for key in ("v11", "v19b"):
                p = root / "checks" / (q.version(key) + "-code.json")
                save(p, {"arm":key})
                pins[key] = filehash(p)
            work.mkdir(parents=True)
            (work.parent / "v42.log").touch()
            transfer = n.Transfer(dict(order=[*stages, "v19b"], checkouts=pins), stages,
                                  {"v11": Job(1)})
            calls, tick = [], [0]
            def start(root, key, log, *, resume=False):
                calls.append((key, resume, tick[0]))
                return Job()
            def clock(t):
                tick[0] += 1
                self.assertLess(tick[0], 24)
            with (patch.object(q, "git", return_value="pin"), patch.object(q.replay_input, "verify"),
                  patch.object(q, "DISK_FLOOR", 0), patch.object(q.time, "sleep", side_effect=clock),
                  patch.object(q, "call", side_effect=lambda *a: Job()), patch("builtins.print"),
                  patch("research_protocol.replay_recovery.can_resume", return_value=True),
                  patch.object(q, "run_one", side_effect=start)):
                q.launch(root, takeover=transfer)
            self.assertEqual([(k,r) for k,r,i in calls], [("v11",True), ("v19b",False)])
            self.assertLess(calls[0][2], calls[1][2])
            result = read(work / "status.json")["stages"]
            self.assertEqual(result["v19"], "incomplete")
            self.assertEqual(result["v19b"], "complete")

    @unittest.skipUnless(sys.platform == "linux", "The actual server uses Linux /proc")
    def test_live_handoff_in_private_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            engine = root / "replay16/engine"
            pkg = engine / "research_protocol"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").touch()
            dst = root / "code" / q.version("v11")
            dst.mkdir(parents=True)
            (dst / "run.py").write_text(
                "import time, pathlib\n"
                "while not pathlib.Path('finish').exists(): time.sleep(.05)\n"
                "pathlib.Path('receipt.json').write_text('{}')\n", encoding="utf-8")
            (pkg / "replay_queue.py").write_text(
                """from pathlib import Path
import sys, subprocess, fcntl, time
r = Path(sys.argv[1])
f = (r / "replay16/queue.lock").open("a")
fcntl.flock(f, fcntl.LOCK_EX)
name = "replay16-v11-80-v1"
p = subprocess.Popen([sys.executable,"-B","-u","run.py","start","--dataset",
    str(r/"datasets/fresh80-development-v1"),"--workspace",str(r/"lab"),"--run",
    name,"--config","profiles/final.json","--foreground"],cwd=r/"code"/name)
(r/"ready").write_text(str(p.pid))
time.sleep(30)
""", encoding="utf-8")
            save(root / "replay16/batch-v1/status.json", dict(stages=prefix()))
            plan = n.amend(prefix())
            proc = subprocess.Popen([sys.executable, "-B", "-u", "-m",
                "research_protocol.replay_queue", str(root)], cwd=engine, start_new_session=True)
            try:
                for _ in range(150):
                    if (root/"ready").exists() and n.process(proc.pid)[1] == "S":
                        break
                    time.sleep(.02)
                pid = int((root/"ready").read_text())
                with patch.object(n, "save", side_effect=OSError("cannot write")):
                    with self.assertRaises(OSError):
                        n.transfer(root, proc.pid, plan)
                (root/"replay16/batch-v2").rmdir()
                for _ in range(100):
                    if n.process(proc.pid)[1] == "S":
                        break
                    time.sleep(.01)
                self.assertIsNone(proc.poll())
                result = n.transfer(root, proc.pid, plan)
                proc.wait(timeout=3)
                worker = result.jobs["v11"]
                self.assertEqual(worker.pid, pid)
                self.assertIsNone(worker.poll())
                with n.lock(root/"replay16/queue.lock"):
                    worker.directory = dst
                    (dst/"finish").touch()
                    for _ in range(100):
                        if worker.poll() is not None:
                            break
                        time.sleep(.03)
                    self.assertEqual(worker.poll(), 0)
            finally:
                (dst/"finish").touch()
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=3)
