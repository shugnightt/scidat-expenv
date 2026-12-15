import ast
from pathlib import Path
import random
import shutil
import tempfile
import unittest

from generation.passages import address, assemble, checked_spans, select, SEPARATOR
from generation.records import digest
from pipeline.io import hexdigest, read
from research_protocol.extract_audit import reference
from research_protocol.extract_plan import EXTRACT, TASK, valid_writer, proposal
from research_protocol.materialize import ROOT, ARMS, extracted
from research_protocol.render import validate_pair


def make(rows):
    text = ""
    spans = []
    for i,r in enumerate(rows):
        if i:
            text += "\n \u00a0 "
        spans.append([len(text),len(text)+len(r)])
        text += r
    return text,spans


class ContextTest(unittest.TestCase):
    def test_pairs_budget_and_gap(self):
        rng = random.Random(6751)
        for n in (1,2,4,8,11,30,55,110,197):
            for _ in range(5):
                text,spans = make([rng.choice(["École","Текст","Ｔｅｘｔ","Письмо","text","Наука"])+
                                  rng.choice([" 12!"," 1?"," {words}"," foo "])+"x"*rng.randint(1,100)
                                  for i in range(n)])
                loc = select(text,spans)
                self.assertEqual(loc,reference(text,spans))
                self.assertLessEqual(sum(b-a for a,b in loc),len(text)//4)
                start = {a:i for i,(a,b) in enumerate(spans)}
                stop = {b:i for i,(a,b) in enumerate(spans)}
                pairs = any(spans[i+1][1]-a<=len(text)//4 for i,(a,b) in enumerate(spans[:-1]))
                if pairs:
                    self.assertTrue(loc)
                end = -2
                for a,b in loc:
                    self.assertGreater(start[a],end+1)
                    self.assertEqual(stop[b]-start[a],int(pairs))
                    end = stop[b]

    def test_ranking_and_fallback(self):
        text,spans = make(["abcde"]*16)
        loc = select(text,spans)
        self.assertEqual(loc,[[0,spans[1][1]],[spans[4][0],spans[5][1]]])
        text,spans = make(["ab", "d"*110, "c"])
        self.assertEqual(select(text,spans),[[0,2],spans[2]])
        self.assertEqual(select("abc",[[0,3]]),[])

    def test_coverage_seal(self):
        text,spans = make(["abcde","word","final"])
        name = address("s",text)
        def seal(positions):
            data = dict(spans=positions,text_sha256=hexdigest(text.encode()),method_sha256="s")
            return dict(data,payload_sha256=digest(data))
        self.assertEqual(checked_spans(text,name,seal(spans)),spans)
        for loc in ([],spans[1:],spans[:-1],[spans[0],spans[2]],[spans[0],*spans],[[0,6],*spans[1:]]):
            with self.assertRaises(ValueError):
                checked_spans(text,name,seal(loc))
        with self.assertRaises(ValueError):
            checked_spans(text,name,dict(seal(spans),payload_sha256="x"))
        with self.assertRaises(ValueError):
            checked_spans(text,name+"bad",seal(spans))

    def test_exposure(self):
        text,spans = make(["word "+str(j)+" {words}" for j in range(44)])
        for lang in ("ru","en"):
            source = dict(text=text,lang=lang,_verified_spans=spans)
            x,y = [proposal(mode)["article"][lang] for mode in EXTRACT]
            self.assertEqual(dict(x,passages="extract-only"),y)
            a,b = assemble(x,source,"TASK"),assemble(y,source,None)
            self.assertTrue(a.startswith("TASK\n\n"))
            self.assertTrue(b.startswith(y["infer"]+"\n\n"))
            self.assertEqual(a.split("\n\n",1)[1],b.split("\n\n",1)[1])
            self.assertEqual(a.split(SEPARATOR)[1:-1],[text[i:j] for i,j in reference(text,spans)])
            self.assertNotIn(text,b)
            for form,note in ((x,None),(y,"TASK")):
                with self.assertRaises(ValueError):
                    assemble(form,source,note)

    def test_materialized_checkouts(self):
        for mode,run in EXTRACT.items():
            self.assertEqual(ARMS[mode],run)
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                for k in ("generation","prompts","pipeline"):
                    (root/k).mkdir()
                for path in ("generation/defaults.json","generation/protocol.py","generation/screening.py",
                             "generation/runner.py","pipeline/iteration.py","pipeline/segment_source.py"):
                    shutil.copyfile(ROOT/path,root/path)
                extracted(root,mode)
                pair = read(root/"prompts/pair.json")
                self.assertEqual(pair,proposal(mode))
                validate_pair(pair)
                for f in root.rglob("*.py"):
                    ast.parse(f.read_text(encoding="utf-8"))
                self.assertEqual((root/"generation/study_inherit.py").exists(),mode=="task-extract")
                self.assertEqual((root/"generation/study_sources.py").exists(),mode=="extract-only")
                writer = (root/"generation/study_render.py").read_text(encoding="utf-8")
                self.assertIn("assemble(form,source,summary)",writer)
                self.assertIn("archived_spans(parent,text)",writer)
                self.assertEqual(valid_writer(pair,dict(pair,id="scidat-"+TASK)),mode=="task-extract")
                self.assertIn("with guard,",(root/"pipeline/iteration.py").read_text(encoding="utf-8"))
