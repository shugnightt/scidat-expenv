from copy import deepcopy
from pathlib import Path
import ast
import shutil
import tempfile
import unittest

from generation.protocol import request, settings
from pipeline.io import read
from research_protocol.materialize import ROOT, crossed, prospective
from research_protocol.preflight import input_panel
from research_protocol.render import messages_for as plain_messages
from research_protocol.stage_design import DESIGN, PANEL, legacy_message, task, proposal, valid_writer
from research_protocol.stage_render import messages_for, validate_pair
from research_protocol.stage_trial import expected


class CrossedStages(unittest.TestCase):
    def setUp(self):
        self.v2 = read(ROOT/"prompts/pair.json")
        self.v38 = task()

    def test_wire_equivalence(self):
        cfg = dict(settings({}),reasoning_effort="low",article_reasoning_effort="low",
                   article_max_completion_tokens=65536,stream_deadline_seconds=7200)
        for stage in ("summary","article"):
            self.assertTrue(legacy_message(self.v2[stage],stage))
        for mode,(_,first,second,_) in DESIGN.items():
            pair = proposal(mode,self.v2)
            validate_pair(pair)
            for lang in ("ru","en"):
                src = dict(lang=lang,text="𝔸лфа.  Beta C?\nD — read {text} 2026.")
                for stage,use_2,note in (("summary",first,None),("article",second,"A note {words}.")):
                    block = pair[stage]
                    msg = messages_for(block,stage,src,note)
                    if use_2:
                        ref = request(cfg,self.v2[stage],stage,src,note)
                        self.assertEqual(expected(cfg,block,src,note),ref)
                        self.assertEqual(msg,ref["messages"])
                    else:
                        self.assertEqual(msg,plain_messages(self.v38[stage],stage,src,note))
                    self.assertEqual(msg,expected(cfg,block,src,note)["messages"])
                    self.assertEqual(src["text"] in msg[-1]["content"],stage=="summary")

    def test_changed_roles_and_inheritance(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            self.base(path)
            prospective(path,"refresh-base")
            plain = read(path/"prompts/pair.json")
        old = proposal("notes-detailed",self.v2)
        for mode,parent in (("notes-plain",old),("task-detailed",plain)):
            pair = proposal(mode,self.v2)
            self.assertTrue(valid_writer(pair,parent))
            self.assertFalse(valid_writer(pair,pair))
            broken = deepcopy(pair)
            if "text" in broken["article"]:
                broken["article"]["text"] += "!"
            else:
                broken["article"]["en"]["text"] += "!"
            self.assertFalse(valid_writer(broken,parent))
            changed = deepcopy(pair)
            changed["article"] = dict(text="{text}",system="")
            with self.assertRaises(ValueError):
                validate_pair(changed)
        with self.assertRaises(ValueError):
            proposal("notes-plain",dict(self.v2,id="different"))

    @staticmethod
    def base(root):
        for k in ("generation","prompts","pipeline"):
            (root/k).mkdir()
        for path in ("generation/defaults.json","generation/protocol.py","generation/screening.py",
                     "generation/runner.py","pipeline/iteration.py"):
            shutil.copyfile(ROOT/path,root/path)

    def test_clean_checkout(self):
        for mode,(run,_,_,parent) in DESIGN.items():
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                self.base(root)
                crossed(root,mode)
                self.assertEqual(input_panel(mode),PANEL)
                pair = read(root/"prompts/pair.json")
                self.assertEqual(pair["id"],"scidat-"+run)
                self.assertEqual(pair,proposal(mode,self.v2))
                self.assertEqual(read(root/"generation/defaults.json"),
                                 dict(settings({}),reasoning_effort="low",article_reasoning_effort="low",
                                      article_max_completion_tokens=65536,stream_deadline_seconds=7200))
                runner = (root/"generation/runner.py").read_text(encoding="utf-8")
                self.assertIn('digest(["refresh240-v1", x])',runner)
                self.assertIn('from .study_screening import summary_length_screening',runner)
                self.assertEqual("reuse(job," in runner,bool(parent))
                self.assertEqual((root/"generation/study_inherit.py").is_file(),bool(parent))
                for f in root.rglob("*.py"):
                    ast.parse(f.read_text(encoding="utf-8"))
