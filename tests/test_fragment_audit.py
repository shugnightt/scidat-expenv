from types import SimpleNamespace
import unittest

from generation.originality import words
from generation.records import digest
from pipeline.io import hexdigest
from research_protocol.fragment_audit import all_sources, comparison, rotation, summarize, records


class Traces(unittest.TestCase):
    def test_control_rotation(self):
        meta = {str(i):dict(lang=["en","ru"][i%2],quintile=1+i%3,duplicate_group=i) for i in range(24)}
        pairs = rotation(meta)
        self.assertEqual(pairs,rotation(dict(reversed(list(meta.items())))))
        self.assertTrue(all(i!=j and meta[i]["lang"]==meta[j]["lang"] and
                            meta[i]["quintile"]==meta[j]["quintile"] for i,j in pairs.items()))
        with self.assertRaises(ValueError):
            rotation({"a":meta["1"]})

    def test_other_sources(self):
        abc = words("a b c d e f g h")
        check = all_sources(dict(A=abc,B=("x",)+abc,C=abc+("z",),D=words("x y z")))
        self.assertEqual(check("B",abc),{"A":0,"C":0})
        self.assertEqual(check("A",abc+("z",)),{"B":0,"C":0})
        self.assertFalse(check("A",abc[1:]))
        self.assertEqual(check("C",("other",)+abc),{"A":1,"B":1})

    def test_unknown_boundaries_are_not_zeros(self):
        src = words("a b c d e f g h")
        r = comparison(src,src,[src],None)
        summary = summarize([dict(hm=r,hg=r,writer={},status="ok",other_h8={},hsg={"8":1}),
                             dict(status="excluded",reason="screen")])
        self.assertEqual(summary["no_boundary"],1)
        self.assertEqual(summary["hg"]["target_units"]["available"],0)
        self.assertEqual(summary["hg"]["source_units"]["complete"],1)
        self.assertEqual(summary["both"],1)
        self.assertEqual(summary["hg"]["without50"],1)
        self.assertEqual(summary["losses"],{"screen":1})

    def test_archived_records(self):
        prefix = "provenance/a/generation/documents/"+hexdigest(b"sid")+"/summary/"
        q = dict(source_id="sid",stage="summary",stage_sha256="k",
                 payload={"messages":[{"role":"user","content":"test"}]})
        reply = dict(raw="A  B",normalized="A B",meta={"finish_reason":"stop"})
        a = dict(state="succeeded",stage_sha256="k",response=reply)
        files = {prefix+name:dict(sha256=digest(obj),record=obj)
                 for name,obj in [("request.json",q),("attempt-001.json",a)]}
        read = records(SimpleNamespace(files=files,json=files.__getitem__))
        self.assertTrue(read("sid","summary")[2]["inherited"])
        self.assertIsNone(read("sid","article"))
        live = prefix.split("provenance/a/")[1]
        local = dict(q,stage_sha256="new signature")
        files[live+"request.json"] = dict(sha256=digest(local),record=local)
        lookup = lambda:records(SimpleNamespace(files=files,json=files.__getitem__))("sid","summary")
        self.assertEqual(lookup(),read("sid","summary"))
        changed = dict(local,payload={"messages":[{"role":"user","content":"other"}]})
        files[live+"request.json"] = dict(sha256=digest(changed),record=changed)
        with self.assertRaisesRegex(ValueError,"Different request"):
            lookup()
        files[live+"request.json"] = dict(sha256=digest(local),record=local)
        files[live+"attempt-001.json"] = files[prefix+"attempt-001.json"]
        with self.assertRaisesRegex(ValueError,"competing"):
            lookup()
        reply["raw"]="changed"
        with self.assertRaises(ValueError):
            read("sid","summary")
