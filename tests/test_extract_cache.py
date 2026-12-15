from types import SimpleNamespace
import unittest

from research_protocol.extract_anchor import BASE, DIRECT, FIRST, INHERIT, methods, provenance
from research_protocol.segment_extracted import adjusted


def sample(name, d):
    return SimpleNamespace(run_id=name, conditions=dict(dataset_manifest_sha256="M", synthetic=False),
                           lineage=dict(input_manifest_sha256="H", run_id=name), json=lambda key:d)


class CacheTest(unittest.TestCase):
    def test_receipt(self):
        src = sample(BASE,{})
        record = dict(use_cache=True,differences=[],parents={FIRST:{},BASE:src.lineage},
                      signatures={FIRST:{"a":1},BASE:{"a":1}})
        provenance(sample(DIRECT,record),src)
        for key,value in (("use_cache",False), ("differences",["s"]), ("parents",{FIRST:{},BASE:{}}),
                          ("signatures",{FIRST:{"a":1},BASE:{"a":2}})):
            with self.assertRaises(ValueError):
                provenance(sample(DIRECT,dict(record, **{key:value})),src)
        provenance(sample(INHERIT,dict(src.lineage, replayed=[])),src)
        with self.assertRaises(ValueError):
            provenance(sample(INHERIT,dict(src.lineage, run_id=FIRST)),src)

    def test_inventory(self):
        rows = {"sentence-boundaries/"+k+".json":dict(text_sha256=k,method_sha256="m") for k in "ab"}
        src = SimpleNamespace(files=rows, json=lambda k:rows[k])
        self.assertEqual(methods(src,set("ab")),"m")
        with self.assertRaises(ValueError):
            methods(src, set("bc"))
        rows["sentence-boundaries/b.json"]["method_sha256"] = "x"
        with self.assertRaises(ValueError):
            methods(src,set("ab"))

    def test_limited_change(self):
        src = b"    from .passages import archived_spans\n"
        self.assertEqual(adjusted(src+b"    return archived_spans(parent, text)\n"),
                         b"    from .study_anchor import verified_spans as archived_spans\n"
                         b"    return archived_spans(parent, text)\n")
        for bad in (b"",src+src):
            with self.assertRaises(ValueError):
                adjusted(bad)
