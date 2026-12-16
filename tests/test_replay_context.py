from contextlib import nullcontext
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from generation import passages
from generation.records import digest
from pipeline.io import filehash, hexdigest
from research_protocol import replay_context as context, replay_input
from research_protocol.replay_context import ARMS


def sample(tag, train, other):
    roles, texts = {}, {}
    for lang in ("ru", "en"):
        for q in range(1, 6):
            for role, n in (("train", train), ("validation", other), ("internal_test", other)):
                for j in range(n):
                    sid = f"{tag}-{lang}-{q}-{role}-{j}"
                    text = " ".join(f"{sid} synthetic {k:02d}." for k in range(16))
                    roles[sid] = dict(lang=lang, group=sid, h=hexdigest(text.encode()),
                                      quintile=q, role=role)
                    texts[sid] = text
    return roles, texts


def envelope(value):
    return dict(sha256=digest(value), record=value)


class SyntheticArchive:
    """In-memory stand-in for an already checked ZIP. No external files or real inputs."""

    def __init__(self, run, manifest, sources):
        self.run_id = run
        self.conditions = {"synthetic": False}
        self.lineage = dict(run_id=run, input_manifest_sha256=manifest)
        snapshot = dict(id=run)
        self.files = {"generation/snapshot.json": envelope(snapshot), "cohort.json": []}
        for source in sources:
            sid, text = source["source_id"], source["text"]
            prefix = "generation/documents/" + hexdigest(sid.encode()) + "/summary/"
            payload = dict(material=text)
            sig = digest(dict(snapshot_sha256=digest(snapshot), source_id=sid, stage="summary",
                              request_sha256=digest(payload)))
            self.files[prefix + "request.json"] = envelope(
                dict(stage="summary", source_id=sid, stage_sha256=sig, payload=payload))
            self.files[prefix + "attempt-000001.json"] = envelope(
                dict(stage_sha256=sig, attempt=1, state="rejected"))
            brief = f"task {run} {sid}"
            meta = dict(finish_reason="stop", status="complete")
            self.files[prefix + "attempt-000002.json"] = envelope(
                dict(stage_sha256=sig, attempt=2, state="succeeded",
                     response=dict(raw=brief + "\n", normalized=brief, meta=meta)))
            name = "corpus/" + sid + ".txt"
            self.files[name] = f"draft {run} {sid}".encode()
            self.files["cohort.json"].append(
                dict(source_id=sid, duplicate_group=sid, lang=source["lang"], status="ok",
                     source_sha256=hexdigest(text.encode()), summary_chars=len(brief),
                     article_path=name, article_sha256=hexdigest(self.files[name]), article_meta=meta))
            method = "synthetic"
            filename = "sentence-boundaries/" + passages.address(method, text)
            width = len(text.split(".", 1)[0]) + 2
            row = dict(method_sha256=method, text_sha256=hexdigest(text.encode()),
                       spans=[[i, i + width - 1] for i in range(0, len(text), width)])
            self.files[filename] = dict(row, payload_sha256=digest(row))

    def json(self, name):
        return self.files[name]

    def bytes(self, name):
        return self.files[name]


class ReplayContext(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.checkout = self.root / "isolated"
        self.checkout.mkdir()
        (self.root / "lab").mkdir()
        panel = self.root / "datasets" / replay_input.PANEL
        panel.mkdir(parents=True)
        manifest = panel / "manifest.json"
        manifest.write_bytes(b"{}")
        self.roles, texts = sample("target", 6, 1)
        self.sources = [dict(source_id=sid, text=text, lang=self.roles[sid]["lang"])
                        for sid, text in texts.items()]
        self.references, self.examples = sample("example", 20, 2)
        self.parents = {name: SyntheticArchive(name, filehash(manifest), self.sources)
                        for name in (context._BASE, context._TASK)}
        for mock in (
            patch.dict(os.environ, SCIDAT_PARENT_WORKSPACE=str(self.root / "lab")),
            patch("research_protocol.replay_input.verify", return_value=self.roles),
            patch("pipeline.iteration.sources_from", return_value=({}, self.sources)),
            patch("pipeline.segment_source.open_parent", side_effect=lambda p: nullcontext(self.parents[p.stem])),
            patch("research_protocol.workshop.registered", return_value=(self.references, self.examples, {})),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def sealed(self, key):
        checksum = context.prepare(self.root, key, self.checkout)
        path = self.root / "replay16" / "inputs" / (key + ".json")
        self.assertEqual(filehash(path), checksum)
        self.assertEqual(list(self.checkout.iterdir()), [])
        return checksum, json.loads(path.read_bytes())["assignments"]

    def test_extracts_share_source_only(self):
        a, rows = self.sealed("v49")
        b, controls = self.sealed("v50")
        for src in (self.sources[0], self.sources[-1]):
            sid, lang = src["source_id"], src["lang"]
            left = rows[sid]["links"]["selected"]
            self.assertTrue(left)
            self.assertEqual(left, controls[sid]["links"]["selected"])
            self.assertLessEqual(sum(end - start for start, end in left), len(src["text"]) // 4)
            for key, sha in (("v49", a), ("v50", b)):
                result = context.messages(key, ARMS[key]["article"][lang], src, sha)
                self.assertEqual([m["role"] for m in result], ["system", "user"])
                body = result[-1]["content"]
                self.assertEqual(f"task {context._TASK} {sid}" in body, key == "v49")
                self.assertNotIn(src["text"], body)
                for start, end in left:
                    self.assertIn(src["text"][start:end], body)

    def test_order_and_exemplars(self):
        _, rows = self.sealed("v56")
        for lang in ("ru", "en"):
            first = [row["links"]["order"][0] for row in rows.values() if row["role"]["lang"] == lang]
            self.assertEqual(first.count(context._BASE), 20)
            self.assertEqual(first.count(context._TASK), 20)
        for sid, row in rows.items():
            self.assertEqual(row["args"]["text"], f"task {context._BASE} {sid}")
            for name, run in zip(("first", "second"), row["links"]["order"], strict=True):
                self.assertEqual(row["args"][name], f"draft {run} {sid}")
        sha, rows = self.sealed("v58")
        refs = {sid: row["links"]["reference"] for sid, row in rows.items()}
        self.assertEqual(len(set(refs.values())), 80)
        self.assertFalse(set(refs.values()) & self.roles.keys())
        for sid, ref in refs.items():
            for field in ("quintile", "role", "lang"):
                self.assertEqual(self.roles[sid][field], self.references[ref][field])
        self.assertEqual(sha, self.sealed("v58")[0])
        replacement = deepcopy(self.references)
        replacement[refs[next(iter(refs))]]["h"] = next(iter(self.roles.values()))["h"]
        with self.assertRaises(ValueError):
            context._reference_map(self.roles, replacement)

    def test_review_and_isolated_copy(self):
        sha, _ = self.sealed("v59")
        # No study package, data or instructions beside this standalone renderer.
        path = self.checkout / "replay_context.py"
        path.write_bytes(Path(context.__file__).read_bytes())
        spec = importlib.util.spec_from_file_location("isolated", path)
        renderer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(renderer)
        src = self.sources[-1]
        review, article = (ARMS["v59"][stage][src["lang"]] for stage in ("summary", "article"))
        first = renderer.messages("v59", review, src, sha)[-1]["content"]
        last = renderer.messages("v59", article, src, sha, "review {text}")[-1]["content"]
        self.assertIn(src["text"], first)
        self.assertNotIn(src["text"], last)
        self.assertIn("review {text}", last)
        for body in (first, last):
            self.assertIn("task " + context._BASE, body)
            self.assertIn("draft " + context._BASE, body)
        for form, summary in ((article, None), (review, "report"), (article, "  ")):
            with self.assertRaises(ValueError):
                renderer.messages("v59", form, src, sha, summary)

    def test_seal_and_link_failures(self):
        sha, _ = self.sealed("v58")
        src = self.sources[0]
        form = ARMS["v58"]["article"][src["lang"]]
        for case in (dict(src, text="changed"), dict(src, lang="en"), dict(src, source_id="missing")):
            with self.assertRaises(ValueError):
                context.messages("v58", form, case, sha)
        with self.assertRaises(ValueError):
            context.messages("v58", dict(form, system="other"), src, sha)
        (self.root / "replay16/inputs/v58.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            context.messages("v58", form, src, sha)
        with self.assertRaises(ValueError):
            context.prepare(self.root, "v58", self.checkout)
        parent = self.parents[context._TASK]
        parent.files[parent.files["cohort.json"][0]["article_path"]] = b"changed"
        with self.assertRaises(ValueError):
            context.prepare(self.root, "v56", self.checkout)
        self.assertFalse((self.root / "replay16/inputs/v56.json").exists())
        self.parents[context._BASE].lineage["input_manifest_sha256"] = "changed"
        with self.assertRaises(ValueError):
            context.prepare(self.root, "v50", self.checkout)


if __name__ == "__main__":
    unittest.main()
