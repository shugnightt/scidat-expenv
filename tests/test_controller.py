"""Controller invariants, including an API-free run in an isolated directory."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile

from series import catalog
from series.run import ROOT, next_batch, read, hexdigest, ready_for_next, save


class ControllerTests(unittest.TestCase):
    def test_overlap_backpressure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertTrue(ready_for_next(root, [], 5))
            self.assertFalse(ready_for_next(root, ["a"], 5))
            state = root/"runs/a/status.json"
            for done, allowed in ((0,False),(14,False),(15,True),(19,True)):
                save(state, dict(status="running", stage="generation", total=20, done=done))
                self.assertEqual(ready_for_next(root, ["a"], 5), allowed)
                self.assertFalse(ready_for_next(root, ["a"], 0))
                self.assertFalse(ready_for_next(root, ["a","b"], 5))
            save(root/"runs/b/result/cohort.json", [])
            self.assertTrue(ready_for_next(root, ["a","b"], 5))
            self.assertFalse(ready_for_next(root, ["a","b","c"], 5))
            save(state, dict(status="failed", stage="generation", total=20, done=18))
            self.assertFalse(ready_for_next(root, ["a"], 5))

    def test_deficits(self):
        plan = dict(name="s", batch_per_language=10, target=11,
                    order={l:[l+str(i) for i in range(19)] for l in ("ru","en")})
        a = next_batch(plan, [])
        b = next_batch(plan, [a])
        self.assertEqual(b["ids"], {"ru":["ru10"], "en":["en10"]})
        self.assertIsNone(next_batch(plan, [a,b]))
        a["accepted"] = dict(ru=a["ids"]["ru"], en=a["ids"]["en"][:-2])
        c = next_batch(plan, [a,b])
        self.assertEqual(c["ids"], {"ru":[], "en":["en11","en12"]})
        self.assertIsNone(next_batch(plan, [a,b,c]))
        c["ids"]["en"].reverse()
        with self.assertRaises(ValueError):
            next_batch(plan, [a,b,c])

    def test_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            records = []
            with zipfile.ZipFile(root / "pool.zip","w") as z:
                for i, lang in enumerate(("ru","en","ru","en"),1):
                    text = " ".join(
                        f"Consider an artificial sequence of measurements in group {j} with two decimal places for sensor {i}."
                        if lang=="en" else
                        f"В этой искусственной последовательности величин в группе {j} рассмотрим показания прибора {i}."
                        for j in range(1,56))
                    raw = text.encode()
                    h = hexdigest(raw)
                    name = f"{i}.txt"
                    z.writestr("documents/"+name, raw)
                    records.append(dict(file=name, group=str(i), lang=lang, test_flags="000",
                                        publication=hexdigest(str(i).encode()), raw_sha256=h, raw_bytes=len(raw),
                                        chars=len(text), sha256=h, match_sha256=hexdigest(text.casefold().encode())))
                pool = dict(count=4, languages=dict(ru=2,en=2),duplicate_groups=4,
                            pool_bytes=sum(r["raw_bytes"] for r in records))
                z.writestr("manifest.json", json.dumps(dict(schema="filtered-v1",pool=pool,
                                                          normalization={},documents=records)))
            dest = root/"catalog"
            catalog.install(root/"pool.zip", dest)
            argv = [sys.executable, "-B", "-m", "series.run", "start", "--id", "sample-v1", "--seed", "42",
                    "--workspace", str(root), "--catalog", str(dest), "--synthetic", "--target","2"]
            study = root/"studies/sample-v1"
            for _ in range(2):
                result = subprocess.run(argv, cwd=ROOT, capture_output=True, timeout=220)
                if result.returncode:
                    logs = [p.read_bytes()[-1800:] for p in (study/"logs").glob("*.log")]
                    self.fail(repr((result.stdout[-400:],result.stderr[-1800:],logs)))
                self.assertEqual(read(study/"state.json")["status"], "complete")
                self.assertEqual(read(study/"finished.json")["counts"], dict(ru=2,en=2))
                self.assertTrue(read(study/"reports/segments.json")["stats"]["all"]["n"] >= 4)
                self.assertEqual(len(read(study/"selected.json")["used"]),4)
