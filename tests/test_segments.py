import csv
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from pipeline.archive import MANIFEST, import_run
from pipeline.io import canonical, filehash, hexdigest, read, save
from pipeline.segment_source import digest, documents, open_parent
from pipeline.segments import (ARCHIVE_MANIFEST, FILES, ZIP_NAME, build_zip, create, fixture_ends,
                               parameters, receipt_for, segment_document, verify_release)


def parent_zip(root, run_id="parent-1", *, en_short=False):
    """Small valid parent delivery with a one-sided yield, an emoji and original CRLF."""
    data = {}
    sources, cohort, members = [], [], []
    for lang in ("en", "ru"):
        sid = "work-" + lang
        # A duplicated original may have another source_id in a different version.
        if run_id != "parent-1":
            sid += "-copy"
        human = "🔬" * 5000 + ".\r\n" + "ё" * 5001 + "!  "
        ai = "short article."
        if lang == "en":
            human, ai = ai, human
        if en_short:
            human = ai = "short article."
        source = {"source_id": sid, "lang": lang, "duplicate_group": "work-" + lang,
                  "path": "texts/" + sid + ".txt", "sha256": hexdigest(human.encode())}
        sources.append(source)
        meta = {"status": "complete", "finish_reason": "stop"}
        article = {"source_id": sid, "lang": lang, "status": "ok", "reason": None,
                   "source_path": "input/" + source["path"], "article_path": "corpus/" + sid + ".txt",
                   "source_sha256": source["sha256"], "article_sha256": hexdigest(ai.encode()),
                   "source_chars": len(human), "generated_chars": len(ai),
                   "summary_meta": meta, "article_meta": meta}
        cohort.append(article)
        fields = ("source_id", "lang", "status", "reason", "source_sha256", "article_sha256",
                  "source_chars", "generated_chars")
        members.append({**{k: article[k] for k in fields}, "human_status": "ok", "generated_status": "ok"})
        data[article["source_path"]] = human.encode()
        data[article["article_path"]] = ai.encode()
    buf = io.StringIO(newline="")
    csv_writer = csv.DictWriter(buf, fieldnames=members[0])
    csv_writer.writeheader()
    csv_writer.writerows(members)
    inputs = {"documents": sources}
    data.update({"conditions.json": canonical({"run_id": run_id, "synthetic": True,
                                                "dataset_manifest_sha256": digest(inputs)}),
                 "input/manifest.json": canonical(inputs), "cohort.json": canonical(cohort),
                 "tables/memberships.csv": buf.getvalue().encode(), "report.html": b"<html></html>",
                 "measurements.json": b"[]", "tables/summary.json": canonical(
                    [{"scope": scope, "n_pairs": n} for scope, n in (("ALL", 2), ("EN", 1), ("RU", 1))])})
    manifest = {"schema_version": 1, "run_id": run_id, "files": [
        {"path": k, "size": len(v), "sha256": hexdigest(v)} for k, v in data.items()]}
    path = root / (run_id + ".zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, value in data.items():
            z.writestr(name, value)
        z.writestr(MANIFEST, canonical(manifest))
    save(path.with_suffix(".receipt.json"), {"run_id": run_id, "boundary": "verified_archive_ready",
                                            "size": path.stat().st_size, "sha256": filehash(path)})
    return path


class SegmentTests(unittest.TestCase):
    def test_standalone_verification_compares_registered_segmenter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with open_parent(parent_zip(root)) as parent:
                docs = documents(parent)
                expected = create(parent, docs, "cuts", root, parameters(True, "cpu"))
                release = root / "exports/segments/cuts"
                self.assertEqual(verify_release(release, parent, docs), expected)
                path = release / ZIP_NAME
                with zipfile.ZipFile(path) as archive:
                    for name in FILES:
                        (root / name).write_bytes(archive.read(name))
                passport = read(root / "passport.json")
                live = deepcopy(parameters(False, "cpu")["segmenter"])
                altered_weights = deepcopy(live)
                altered_weights["resources"]["assets"][0]["files"]["model.safetensors"]["sha256"] = "0"*64
                altered_tokenizer = deepcopy(live)
                altered_tokenizer["resources"]["assets"][1]["revision"] = "a"*40
                fixture = passport["parameters"]["segmenter"]
                cases = [(altered_weights, {"device":"cpu"}, "зарегистрированного профиля"),
                         (altered_tokenizer, {"device":"cpu"}, "зарегистрированного профиля"),
                         ({**live, "predict_proba_stride": 32}, {"device":"cpu"}, "зарегистрированного профиля"),
                         ({**fixture, "punctuation":"."}, passport["runtime"], "зарегистрированного профиля"),
                         (live, passport["runtime"], "условиям выполнения")]
                for model, runtime, error in cases:
                    with self.subTest(error=error, profile=model["profile"]):
                        changed = {**passport, "runtime":runtime,
                                   "parameters":{**passport["parameters"], "segmenter":model}}
                        changed["parameters_sha256"] = digest(changed["parameters"])
                        save(root / "passport.json", changed)
                        path.unlink()
                        manifest = build_zip(root, path, "cuts")
                        save(release / "receipt.json", receipt_for(path, manifest, changed))
                        with self.assertRaisesRegex(ValueError, error):
                            verify_release(release, parent, docs)

    def test_strict_minimum_unicode_tail_and_minimality(self):
        def segment(text, ends=None):
            doc = {"parent_document_id": "doc", "source_id": "s", "source_group_id": "g",
                   "lang": "ru", "label": "human", "chars": len(text)}
            return segment_document("release", doc, text, fixture_ends(text) if ends is None else ends)

        for n in (4999, 5000, 5001):
            p, rows = segment("ё" * (n - 1) + ".")
            self.assertTrue(p["eos_confirmed"])
            self.assertEqual(len(rows), int(n > 5000))
            self.assertEqual(p["remainder"]["chars"], n if n <= 5000 else 0)
        text = "🧪" * 4999 + ".\r\nЁ!   " + "е\u0308" * 2500 + ".\r\n"
        p, rows = segment(text)
        self.assertEqual([(r["start"], r["end"]) for r in rows], [(0, 5004), (5004, len(text)-2)])
        self.assertGreater(rows[0]["bytes"], rows[0]["chars"])
        self.assertTrue(p["eos_confirmed"])
        self.assertEqual("".join(text[r["start"]:r["end"]] for r in rows) + text[p["remainder"]["start"]:], text)
        p, rows = segment(text, [5000])
        self.assertFalse(p["eos_confirmed"])
        self.assertEqual(rows, [])
        self.assertEqual(p["remainder"]["reason"], "no_confirmed_end_over_threshold")
        p, rows = segment("a" * 6000 + ".  ", [])
        self.assertFalse(p["eos_confirmed"])
        self.assertFalse(rows)
        for bad in ([2, 1], [1, 1], [0], [3], [True], [2]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                segment(". ", bad)

    def test_release_archive_import_groups_and_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = parent_zip(root)
            params = parameters(True, "cpu")
            with open_parent(path) as parent:
                docs = documents(parent)
                result = create(parent, docs, "cuts", root, params)
                self.assertEqual(result["parents"], 4)
                self.assertEqual(result["segments"], 4)
                self.assertFalse(result["empty_output"])
                self.assertEqual(create(parent, docs, "cuts", root, params), result)
                with self.assertRaisesRegex(ValueError, "Параметры"):
                    create(parent, docs, "cuts", root, {**params, "test": 1})
            folder = root / "exports/segments/cuts"
            with zipfile.ZipFile(folder / ZIP_NAME) as z:
                rows = [json.loads(line) for line in z.read("segments.jsonl").splitlines()]
                parents = [json.loads(line) for line in z.read("parents.jsonl").splitlines()]
                self.assertCountEqual([row["label"] for row in rows], ["ai", "ai", "human", "human"])
                self.assertEqual(sum(not p["segment_ids"] for p in parents), 2)
                self.assertTrue(all(set(r) == {"segment_id", "lang", "text", "label"} for r in rows))
            imported = import_run(path, root / "import/runs")
            with open_parent(imported) as parent:
                self.assertEqual(verify_release(folder, parent, documents(parent)), result)
            with open_parent(parent_zip(root, "parent-2")) as other:
                others = documents(other)
                self.assertEqual([d["source_group_id"] for d in others], [d["source_group_id"] for d in docs])
                self.assertTrue(set(d["parent_document_id"] for d in others).isdisjoint(
                    d["parent_document_id"] for d in docs))
                with self.assertRaisesRegex(ValueError, "Родительский"):
                    create(other, others, "cuts", root, params)
            with open_parent(parent_zip(root, "empty", en_short=True)) as empty:
                self.assertTrue(create(empty, documents(empty), "empty-cuts", root, params)["empty_output"])

    def test_parent_evidence_and_unconfirmed_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = parent_zip(root)
            imported = import_run(path, root / "runs")
            evidence = imported / "import-verification.json"
            original = evidence.read_bytes()
            evidence.unlink()
            with self.assertRaisesRegex(ValueError, "подтверждения"), open_parent(imported):
                pass
            evidence.write_bytes(original)
            (imported / "result/report.html").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "Повреждён"), open_parent(imported):
                pass
            ext = path.with_suffix(".receipt.json")
            receipt = read(ext)
            for change in ({"boundary": "archive_start"}, {"run_id": "wrong"}, {"size": 1}, {"sha256": "0"*64}):
                save(ext, {**receipt, **change})
                with self.subTest(change=change), self.assertRaises(ValueError), open_parent(path):
                    pass
            save(ext, receipt)
            with open_parent(path) as parent:
                json_read = parent.json
                cohort = json_read("cohort.json")
                parent.json = lambda name: cohort if name == "cohort.json" else json_read(name)
                for bad in ("length", None):
                    cohort[0]["summary_meta"]["finish_reason"] = bad
                    with self.assertRaisesRegex(ValueError, "полного ответа"):
                        documents(parent)
                cohort[0]["summary_meta"]["finish_reason"] = "stop"
                cohort[0]["article_path"] = "../outside.txt"
                with self.assertRaisesRegex(ValueError, "официальная пара"):
                    documents(parent)

    def test_verified_envelope_rejects_relabelled_segment_and_unsafe_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with open_parent(parent_zip(root)) as parent:
                docs = documents(parent)
                create(parent, docs, "cuts", root, parameters(True, "cpu"))
                folder = root / "exports/segments/cuts"
                path = folder / ZIP_NAME
                with zipfile.ZipFile(path) as original:
                    for name in FILES:
                        (root / name).write_bytes(original.read(name))
                data = [json.loads(line) for line in (root / "segments.jsonl").read_bytes().splitlines()]
                data[0]["label"] = "human" if data[0]["label"] == "ai" else "ai"
                (root / "segments.jsonl").write_bytes(b"".join(canonical(r)+b"\n" for r in data))
                passport = read(root / "passport.json")
                passport["output_sha256"]["segments.jsonl"] = filehash(root / "segments.jsonl")
                save(root / "passport.json", passport)
                path.unlink()
                fresh = build_zip(root, path, "cuts")
                save(folder / "receipt.json", receipt_for(path, fresh, passport))
                with self.assertRaisesRegex(ValueError, "метка"):
                    verify_release(folder, parent, docs)
                with zipfile.ZipFile(path, "a") as archive:
                    archive.writestr("../escaped.txt", "unused")
                save(folder / "receipt.json", receipt_for(path, fresh, passport))
                with self.assertRaisesRegex(ValueError, "путь"):
                    verify_release(folder, parent, docs)
                self.assertFalse((folder.parent / "escaped.txt").exists())
