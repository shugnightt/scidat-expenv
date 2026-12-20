import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from series import resources as r


class ProbeTests(unittest.TestCase):
    def test_nested_cgroup_effective_quota(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            leaf = root / "session"
            leaf.mkdir()
            (root / "cpu.max").write_text("800000 100000\n")
            (leaf / "cpu.max").write_text("max 100000\n")
            (root / "memory.max").write_text("68719476736\n")
            (leaf / "memory.max").write_text("34359738368\n")
            (leaf / "memory.peak").write_text("2097152")
            (leaf / "memory.swap.max").write_text("0")
            (leaf / "memory.events").write_text("oom 4\noom_kill 2\n")
            (leaf / "cpu.stat").write_text("usage_usec 25000000\nnr_throttled 4")
            with patch.object(r, "_SYS", root):
                limits = r._limits(leaf)
                usage = r._usage(leaf)
            self.assertEqual(limits["cpu_quota_cores"], 8)
            self.assertEqual(limits["memory_max_bytes"], 34359738368)
            self.assertEqual(limits["swap_max_bytes"], 0)
            self.assertEqual(usage["events"]["oom_kill"], 2)
            self.assertEqual(usage["memory_peak_bytes"], 2097152)
            cpu = r._cpu_delta(dict(usage_usec=5000000, nr_throttled=1), usage["cpu"], 5, 8)
            self.assertEqual((cpu["busy_cores"], cpu["quota_pct"], cpu["throttled_periods"]), (4, 50, 3))

    def test_mount_provenance(self):
        text = ("1 2 3:4 / / rw - overlay overlay rw\n"
                "2 3 4:5 /var/lib/kubelet/pods/private/volumes/kubernetes.io~empty-dir/data /home rw - ext4 /dev/x rw")
        self.assertIsNone(r._mount(Path("/tmp"), text)["persistent_after_recreation"])
        got = r._mount(Path("/home/person/work"), text)
        self.assertEqual(got["storage"], "emptyDir")
        self.assertFalse(got["persistent_after_recreation"])
        self.assertNotIn("private", json.dumps(got))

    @patch.object(r.shutil, "which", return_value="nvidia-smi")
    @patch.object(r.subprocess, "run")
    def test_gpu_zero_and_unavailable(self, invoke, _which):
        invoke.return_value.stdout = "0, Tesla V100, 570.1, 32768, 0, 32512, 0, 42\n"
        card = r._gpus()["devices"][0]
        self.assertEqual((card["used_mib"], card["utilization_pct"]), (0, 0))
        invoke.return_value.stdout = "0, example, 1, 100, 25, 75, [N/A], [N/A]\n"
        self.assertIsNone(r._gpus()["devices"][0]["utilization_pct"])
        invoke.side_effect = OSError("private")
        self.assertEqual(r._gpus(), {"status": "OSError", "devices": []})

    @patch.object(r, "_INTERVAL", .05)
    @patch.object(r.shutil, "which", return_value=None)
    def test_background_with_no_gpu_or_cgroup(self, _which):
        with tempfile.TemporaryDirectory() as tmp, patch.object(r, "_cgroup", return_value=None):
            root = Path(tmp)
            study = root / "studies/demo"
            study.mkdir(parents=True)
            resources = study / "resources"
            (study / "state.json").write_text(json.dumps({"batches": [{"id": "demo-b01", "status": "active"}]}))
            run = root / "runs/demo-b01"
            run.mkdir(parents=True)
            (run / "status.json").write_text('{"stage":"generate","reason":"private-source"}')
            with self.assertRaisesRegex(ValueError, "original failure"):
                with r.monitor(resources):
                    end = time.monotonic() + 5
                    while time.monotonic() < end and not (resources / "live.json").exists():
                        time.sleep(.04)
                    raise ValueError("original failure")
            self.assertEqual(len(list(resources.glob("passport-*.json"))), 1)
            self.assertTrue((resources / "samples.jsonl").exists())
            sample = json.loads((resources / "live.json").read_bytes())
            self.assertEqual(sample["stage_counts"], {"generate": 1})
            self.assertGreater(sample["total_batch_bytes"], 0)
            self.assertEqual(sample["gpu"]["status"], "unavailable")
            for f in resources.iterdir():
                self.assertNotIn(b"private-source", f.read_bytes())


if __name__ == "__main__":
    unittest.main()
