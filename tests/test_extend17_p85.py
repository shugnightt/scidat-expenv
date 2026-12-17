import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from generation.records import digest, write_record
from pipeline.io import hexdigest, read
from research_protocol.extend17_p85 import QUOTAS, choose, configure, stage


def source(i):
    return dict(lang="ru" if i % 2 else "en", source_id=str(i), is_test=False,
                quintile=1 + (i // 2) % 5, duplicate_group="d" + str(i),
                text="Article " + str(i), sha256=hexdigest(str(i).encode()))


class FrozenP85(unittest.TestCase):
    def test_strata_no_test_overlap_or_length(self):
        prior = [source(i) for i in range(120)]
        pool = [source(i) for i in range(110, 260)]
        pool[10]["text"] = "  ARTICLE  1"
        pool[11]["sha256"] = prior[1]["sha256"]
        pool[12]["duplicate_group"] = prior[3]["duplicate_group"]
        pool[13]["is_test"] = True
        roles = {d["source_id"]: dict(d, role="train") for d in pool}
        roles["124"]["role"] = "validation"
        roles["125"]["role"] = "internal_test"
        outcomes = {d["source_id"]: "stop" for d in pool}
        outcomes.update({"126": "length", "128": "not_requested"})
        chosen, audit = choose(pool, roles, prior, outcomes)
        self.assertEqual((chosen, audit), choose(pool[::-1], roles, prior[::-1], outcomes))
        self.assertEqual(len(chosen), 62)
        self.assertEqual(len(audit), len(pool))
        self.assertEqual(audit["126"]["disposition"], "incomplete")
        self.assertEqual(audit["128"]["disposition"], "incomplete")
        self.assertTrue(all(int(d["source_id"]) > 126 for d in chosen))
        for lang in ("ru", "en"):
            self.assertEqual(Counter(d["quintile"] for d in chosen if d["lang"] == lang),
                             dict(enumerate(QUOTAS, 1)))
        with self.assertRaises(ValueError):
            choose(pool[:40], roles, prior, outcomes)

    def test_author_trace_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "generation/documents" / hexdigest(b"id") / "article"
            payload = dict(top_p=0.85, seed=42)
            key = digest(dict(snapshot_sha256="snap", source_id="id", stage="article",
                              request_sha256=digest(payload)))
            write_record(path / "request.json", dict(source_id="id", stage="article",
                                                      stage_sha256=key, payload=payload))
            args = root, "id", "article", "snap", payload
            with self.assertRaises(ValueError):
                stage(*args)
            write_record(path / "attempt-000001.json", dict(stage_sha256=key, attempt=1, state="failed"))
            response = dict(raw="A  B", normalized="A B", meta={"finish_reason": "stop"})
            ok = dict(stage_sha256=key, attempt=2, state="succeeded", response=response)
            write_record(path / "attempt-000002.json", ok)
            reply, files = stage(*args)
            self.assertEqual(reply, response)
            self.assertEqual(len(files), 3)
            with self.assertRaises(ValueError):
                stage(*args[:-1], dict(payload, top_p=0.86))
            with self.assertRaises(ValueError):
                stage(*args, inherited=True)
            write_record(path / "attempt-000002.json", dict(ok, response=dict(response, normalized="C")))
            with self.assertRaises(ValueError):
                stage(*args)

    def test_offline_checkout(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)
            for name in ("generation", "prompts", "pipeline", "transforms"):
                (dst / name).mkdir()
            for name in ("generation/protocol.py", "generation/defaults.json", "generation/screening.py",
                         "pipeline/iteration.py", "transforms/dictionaries.py"):
                shutil.copyfile(project / name, dst / name)
            configure(dst)
            cfg = read(dst / "generation/defaults.json")
            self.assertEqual(cfg["article_sampling"], {"top_p": 0.85})
            self.assertEqual(cfg["article_max_completion_tokens"], 65536)
            it = (dst / "pipeline/iteration.py").read_text(encoding="utf-8")
            self.assertIn("from generation.study_extend17 import generate", it)
            self.assertNotIn("from generation.runner import generate", it)
            self.assertIn("previous=cached(result, parent, args.synthetic)", it)
            for path in dst.rglob("*.py"):
                compile(path.read_text(encoding="utf-8"), str(path), "exec")


if __name__ == "__main__":
    unittest.main()
