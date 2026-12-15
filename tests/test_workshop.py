from pathlib import Path
import ast
import shutil
import tempfile
import unittest
from unittest.mock import patch

from pipeline.io import hexdigest, read
from research_protocol import workshop_render as wr
from research_protocol.materialize import ROOT, ARMS, workshop_arm
from research_protocol.workshop import EXAMPLE, REVIEW, match, proposal
from research_protocol.workshop_audit import counterpart, expected, scores
from research_protocol.preflight import input_panel


class Workshop(unittest.TestCase):
    def groups(self,label):
        return {label+str(i):dict(group=label+str(i),lang="ru" if i<120 else "en",
                                  quintile=1+(i//24)%5,h=hexdigest((label+str(i)).encode()),
                                  role="train" if i%24<20 else "validation" if i%24<22 else "internal_test")
                for i in range(240)}

    def test_permutation(self):
        a,b = self.groups("a"),self.groups("b")
        pairs = match(a,b)
        self.assertEqual(pairs,counterpart(a,b))
        self.assertEqual(set(pairs.values()),set(b))
        self.assertEqual(pairs,match(dict(reversed(list(a.items()))),b))
        for sid,k in pairs.items():
            for col in ("lang","quintile","role"):
                self.assertEqual(a[sid][col],b[k][col])

    def test_no_leaks(self):
        a,b = self.groups("a"),self.groups("b")
        with self.assertRaises(ValueError):
            match(a,a)
        for key,val in (("role","internal_test"),("quintile",2),("h",a["a1"]["h"])):
            with self.assertRaises(ValueError):
                match(a,dict(b,b0=dict(b["b0"],**{key:val})))

    def test_render(self):
        for mode in (EXAMPLE,REVIEW):
            pair = proposal(mode)
            wr.validate_pair(pair)
            with self.assertRaises(ValueError):
                wr.validate_pair(dict(pair,route="test"))
            for lang in ("ru","en"):
                src = dict(source_id="target",text="H private document {brief}",lang=lang)
                s = dict(role={"lang":lang},h=hexdigest(src["text"].encode()))
                book = dict(assignments=dict(target=s))
                doc = (dict(example="foreign example {text}") if mode==EXAMPLE else
                       dict(brief="actual note {draft}",draft="actual draft {words}"))
                with patch.object(wr,"current",return_value=(book,dict(target=doc))):
                    for key,note in (("summary",None),("article","New material")):
                        r = wr.messages_for(pair[key],key,src,note)
                        req = expected({"model":"example"},pair[key],src,doc,note)
                        self.assertEqual(r,req["messages"])
                        x = r[-1]["content"]
                        self.assertEqual(src["text"] in x,not note)
                        for val in doc.values():
                            self.assertEqual(x.count(val),int(bool(note) or mode==REVIEW))
                        if note:
                            self.assertTrue(x.startswith(note) and x.endswith(pair["delivery"][lang]))
                    with self.assertRaises(ValueError):
                        wr.messages_for(pair["article"],"article",dict(src,text="Altered."),"Brief")

    def test_checkouts(self):
        for mode in (EXAMPLE,REVIEW):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                for k in ("generation","prompts","pipeline"):
                    (root/k).mkdir()
                for path in ("generation/defaults.json","generation/protocol.py","generation/screening.py",
                             "generation/runner.py","pipeline/iteration.py"):
                    shutil.copyfile(ROOT/path,root/path)
                workshop_arm(root,mode)
                pair = read(root/"prompts/pair.json")
                self.assertEqual(pair["id"],"scidat-"+ARMS[mode])
                self.assertEqual(input_panel(mode),pair["panel"])
                wr.validate_pair(pair)
                for f in root.rglob("*.py"):
                    ast.parse(f.read_text(encoding="utf-8"))
                runner = (root/"generation/runner.py").read_text(encoding="utf-8")
                self.assertIn("refresh240-v1",runner)
                self.assertIn("stamp(output_dir",runner)
                self.assertEqual("reuse(job," in runner,mode==EXAMPLE)

    def test_reuse_identity(self):
        a = "One two three four five six seven eight nine ten"
        b = "eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
        k = scores(a+" "+b,a,"title",b,a,b)
        self.assertEqual((k["via_review"],k["h"]["10"],k["draft"]["10"],k["example"]["10"]),(10,10,10,10))
        self.assertTrue(k["changes"])
