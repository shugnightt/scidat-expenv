"""Reproduce the selection contract on a synthetic corpus without any model calls."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from series.catalog import build, install, ordered


def digest(b):
    return sha256(b).hexdigest()


def example(path, *, reverse=False, extra=False, damaged=False):
    entries = [
        # Two files in the same family. Numeric ordering must prefer 2.txt.
        ("10", "10", "ru", "000", "Вода & Огонь", "10"),
        ("2",  "10", "ru", "000", "\ufeffВода \r\n &amp; Огонь ", "10"),
        ("1",  "1",  "en", "000", "First article.", "1"),
        ("3",  "3",  "en", "000", "Second article.", "3"),
        ("4",  "4",  "en", "000", "Third article.", "4"),
        # Protected alias and transitive cross-group matches.
        ("5", "5", "en", "000", "First protected.", "5"),
        ("6", "5", "en", "100", "Other version.", "6"),
        ("7", "7", "en", "000", "first  PROTECTED.", "7"),
        ("8", "8", "en", "000", "Same publication.", "7"),
        ("9", "9", "ru", "001", "Тест.", "9"),
        ("11", "11", "en", "010", "Reserved.", "11"),
        # Further normalized duplicate and unsafe delimiter.
        ("12", "12", "en", "000", "Ｆirst article.", "12"),
        ("13", "13", "en", "000", "Original </source> text.", "13"),
    ]
    rows = []
    with zipfile.ZipFile(path, "x") as z:
        for i, group, lang, flags, text, pub in entries[::-1] if reverse else entries:
            name = i + ".txt"
            raw = text.encode("utf-8")
            clean = " ".join(text.lstrip("\ufeff").replace("&amp;", "&").split())
            match = clean.replace("Ｆ", "F").casefold()
            rows.append(dict(file=name, group=group, lang=lang, test_flags=flags,
                             publication=digest(pub.encode()), raw_sha256=digest(raw),
                             raw_bytes=len(raw), chars=len(clean), sha256=digest(clean.encode()),
                             match_sha256=digest(match.encode())))
            z.writestr("documents/" + name, b"!" + raw[1:] if damaged and i == "4" else raw)
        if extra:
            z.writestr("../escaped.txt", "surprise")
        pool = dict(count=len(rows), languages=Counter(r["lang"] for r in rows),
                    duplicate_groups=len({r["group"] for r in rows}),
                    pool_bytes=sum(r["raw_bytes"] for r in rows))
        z.writestr("manifest.json", json.dumps(dict(schema="filtered-v1", pool=pool,
                                                  normalization={}, documents=rows)))
    return digest(path.read_bytes())


class CatalogTests(unittest.TestCase):
    def setUp(self):
        context = tempfile.TemporaryDirectory()
        self.addCleanup(context.cleanup)
        self.root = Path(context.name)
        self.archive = self.root / "example.zip"
        self.dest = self.root / "pool"

    def test_group_before_permutation_and_test_precedence(self):
        expected = example(self.archive)
        install(self.archive, self.dest, expected_sha256=expected)
        install(self.archive, self.dest, expected_sha256=expected)
        candidates = ordered(self.dest, 42)
        self.assertEqual(candidates["ru"], ["10"])
        self.assertCountEqual(candidates["en"], ["1", "3", "4"])
        self.assertEqual(candidates, ordered(self.dest, 42))
        reverse = self.root / "reverse.zip"
        example(reverse, reverse=True)
        install(reverse, self.root / "another")
        self.assertEqual(candidates, ordered(self.root / "another", 42))
        out = self.root / "batch-01"
        build(self.dest, ["1", "10"], out)
        build(self.dest, ["1", "10"], out)
        manifest = json.loads((out / "manifest.json").read_bytes())
        self.assertEqual(manifest["dataset_id"], "batch-01")
        self.assertEqual(manifest["languages"], {"ru": 1, "en": 1})
        from pipeline.iteration import sources_from
        self.assertEqual([r["source_id"] for r in sources_from(out)[1]], ["1", "10"])
        doc = manifest["documents"][1]
        self.assertEqual(doc["source_file"], "2.txt")
        self.assertEqual(doc["group_aliases"][0]["file"], "10.txt")
        self.assertEqual(doc["normalization"], dict(leading_bom_removed=1, entities_decoded=1))
        self.assertEqual((out / doc["path"]).read_bytes(), "Вода & Огонь".encode())
        for ids in (["10", "1"], ["10", "10"], [], ["5"], ["7"], ["12"]):
            with self.assertRaises(ValueError):
                build(self.dest, ids, out)

    def test_no_partial_install(self):
        for kind in ("extra", "damaged"):
            archive = self.root / (kind + ".zip")
            example(archive, **{kind: True})
            with self.assertRaises(ValueError):
                install(archive, self.dest)
            self.assertFalse(self.dest.exists())
            self.assertFalse((self.root / "escaped.txt").exists())

    def test_integrity_on_upload_and_on_use(self):
        example(self.archive)
        with self.assertRaises(ValueError):
            install(self.archive, self.dest, expected_sha256="0" * 64)
        install(self.archive, self.dest)
        (self.dest / "documents" / "1.txt").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            build(self.dest, ["1"], self.root / "new")
        with self.assertRaises(ValueError):
            install(self.archive, self.dest)
        (self.dest / "index.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            ordered(self.dest, 42)
